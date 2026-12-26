# SGLang Reflection Beam Model PR Optimization History

## Small-batch MoE router on NVFP4 checkpoints

[Beam router PR #51688](https://github.com/sgl-project/sglang/pull/51688) merged on 2026-11-21 UTC. Reviewed the entire 15-line diff in `models/beam.py` (one file, +2/−2).

The checkpoint can use ModelOpt NVFP4 for the experts while the router still reads BF16 activations and an FP32 gate. The change extends the gate to `and quant_scheme in ("bf16", "nvfp4")`. At hidden size 5120 with 256 experts, SM90/SM100-family CUDA devices can issue `tiny_gemm_bf16` for up to 16 contiguous, 16-byte-aligned rows. Compilation, deterministic inference, CPU offload and the Torch fused-op backend take other paths. Larger eager batches can use the router GEMV or BF16x3 cuBLAS path. Check rows per rank and the kernel name when comparing traces. The PR reports two four-GB300 GSM8K runs per serving recipe; this refresh inspected source only. [Current caller and fallbacks](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/beam.py#L396-L440)

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `python/sglang/kernels/ops/elementwise/beam_fused.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254) |
| `python/sglang/kernels/ops/layernorm/beam_fused.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254) |
| `python/sglang/kernels/ops/moe/beam_decode_gemv.py` | [#46401](https://github.com/sgl-project/sglang/pull/46401) |
| `python/sglang/srt/arg_groups/model_overrides/beam.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#52910](https://github.com/sgl-project/sglang/pull/52910), [#54787](https://github.com/sgl-project/sglang/pull/54787), [#57823](https://github.com/sgl-project/sglang/pull/57823) |
| `python/sglang/srt/configs/beam.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254) |
| `python/sglang/srt/models/beam.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254), [#48264](https://github.com/sgl-project/sglang/pull/48264), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#49382](https://github.com/sgl-project/sglang/pull/49382), [#51688](https://github.com/sgl-project/sglang/pull/51688), [#51923](https://github.com/sgl-project/sglang/pull/51923), [#52087](https://github.com/sgl-project/sglang/pull/52087), [#52910](https://github.com/sgl-project/sglang/pull/52910), [#55842](https://github.com/sgl-project/sglang/pull/55842), [#57823](https://github.com/sgl-project/sglang/pull/57823) |
| `test/registered/e2e/models/test_beam_10_b200_pd.py` | [#38024](https://github.com/sgl-project/sglang/pull/38024), [#45254](https://github.com/sgl-project/sglang/pull/45254), [#47619](https://github.com/sgl-project/sglang/pull/47619), [#50510](https://github.com/sgl-project/sglang/pull/50510) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 15
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 15
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-26 | [#45254](https://github.com/sgl-project/sglang/pull/45254) | merged | [Feat] kernels: Beam model support | `python/sglang/srt/models/beam.py`, `python/sglang/srt/entrypoints/openai/responses_tools/beam.py`, `python/sglang/srt/configs/beam.py` |
| 2026-11-01 | [#47619](https://github.com/sgl-project/sglang/pull/47619) | merged | [CI] ci: Re-tier CUDA tests across base, extra, nightly, and weekly by importance | `test/registered/e2e/models/test_beam_10_b200_pd.py` |
| 2026-11-06 | [#48264](https://github.com/sgl-project/sglang/pull/48264) | merged | [Feat] beam: support LoRA for BF16 and FP8 | `python/sglang/srt/models/beam.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/beam.py`, `python/sglang/srt/arg_groups/model_overrides/beam.py` |
| 2026-11-13 | [#49382](https://github.com/sgl-project/sglang/pull/49382) | merged | [Refactor] custom-ar-v2: Share one symmetric workspace per group | `python/sglang/srt/models/beam.py` |
| 2026-11-14 | [#50510](https://github.com/sgl-project/sglang/pull/50510) | merged | [CI] disaggregation: Drop sglang-router from CUDA CI and the NPU PD tests | `test/registered/e2e/models/test_beam_10_b200_pd.py` |
| 2026-11-19 | [#46401](https://github.com/sgl-project/sglang/pull/46401) | merged | [Feat] [NVIDIA] beam: Add the SM103 single-token BF16 MoE kernel | `python/sglang/kernels/ops/moe/beam_decode_gemv.py` |
| 2026-11-21 | [#51688](https://github.com/sgl-project/sglang/pull/51688) | merged | [Perf] beam: Use the tiny FP32 router GEMM for NVFP4 checkpoints | `python/sglang/srt/models/beam.py` |
| 2026-11-30 | [#52087](https://github.com/sgl-project/sglang/pull/52087) | merged | [Refactor] comm: Unify the fused all-reduce kernels into push / pull templates | `python/sglang/srt/models/beam.py` |
| 2026-12-04 | [#51923](https://github.com/sgl-project/sglang/pull/51923) | merged | [Feat] lora: Resolve the default MoE runner for expert LoRA adapters (7/9) | `python/sglang/srt/models/beam.py` |
| 2026-12-05 | [#52910](https://github.com/sgl-project/sglang/pull/52910) | merged | [Feat] [NVIDIA] beam: Serve NVFP4 Beam on RTX PRO 6000 (SM120) | `python/sglang/srt/models/beam.py`, `python/sglang/srt/arg_groups/model_overrides/beam.py` |
| 2026-12-07 | [#55842](https://github.com/sgl-project/sglang/pull/55842) | merged | [Refactor] layers: Move shared helpers out of model modules to their owners | `python/sglang/srt/models/beam.py` |
| 2026-12-14 | [#54787](https://github.com/sgl-project/sglang/pull/54787) | merged | [Feat] model/ergo: Add explicit all-reduce EP, BF16 router GEMM, and breakable prefill CUDA graphs | `python/sglang/srt/arg_groups/model_overrides/beam.py` |
| 2026-12-18 | [#57823](https://github.com/sgl-project/sglang/pull/57823) | merged | [Feat] models: Add BeamForTokenClassification for Iris Content Guard | `python/sglang/srt/models/beam.py`, `python/sglang/srt/arg_groups/model_overrides/beam.py` |
| 2026-12-22 | [#38024](https://github.com/sgl-project/sglang/pull/38024) | merged | [Feat] PD: Make option for custom mem pool generic (backend agnostic) | `test/registered/e2e/models/test_beam_10_b200_pd.py`, `python/sglang/srt/environ.py`, `python/sglang/srt/mem_cache/utils.py` |

## Per-PR Diff Audit Cards

### PR #45254 - [Feat] kernels: Beam model support

- Link: https://github.com/sgl-project/sglang/pull/45254
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/elementwise/beam_fused.py`, `python/sglang/kernels/ops/layernorm/beam_fused.py`, `python/sglang/srt/arg_groups/model_overrides/beam.py`, `python/sglang/srt/configs/beam.py`, `python/sglang/srt/models/beam.py` and 6 files; associated commits `66f79f1a9070`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 83 files, +10295/-469, 13364 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/beam.py` added +1492/-0 (1492 lines); hunks: -0,0 +1,1492; symbols: compute_ssmax_scale, apply_ssmax, depth_scaled_residual, _can_fuse_qk_norm_rope, touching `compute_ssmax_scale, apply_ssmax, depth_scaled_residual`; `python/sglang/srt/entrypoints/openai/responses_tools/beam.py` added +324/-0 (324 lines); hunks: -0,0 +1,324; symbols: ResponseToolChoiceError, flat_namespace_tool_name, flatten_response_tools, response_tool_choice, touching `ResponseToolChoiceError, flat_namespace_tool_name, flatten_response_tools`; `python/sglang/srt/configs/beam.py` added +215/-0 (215 lines); hunks: -0,0 +1,215; symbols: _normalize_rope_parameters, BeamConfig, __init__, _validate_layer_schedules, touching `_normalize_rope_parameters, BeamConfig, __init__`; `test/registered/e2e/models/test_beam_10_b200_pd.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: TestBeam10B200PD, setUpClass, rdma_devices_for, wait_server_ready, touching `TestBeam10B200PD, setUpClass, rdma_devices_for`.
- Code diff details:
  - `python/sglang/srt/models/beam.py` added +1492/-0 (1492 lines); hunks: -0,0 +1,1492; symbols: compute_ssmax_scale, apply_ssmax, depth_scaled_residual, _can_fuse_qk_norm_rope
  - `python/sglang/srt/entrypoints/openai/responses_tools/beam.py` added +324/-0 (324 lines); hunks: -0,0 +1,324; symbols: ResponseToolChoiceError, flat_namespace_tool_name, flatten_response_tools, response_tool_choice
  - `python/sglang/srt/configs/beam.py` added +215/-0 (215 lines); hunks: -0,0 +1,215; symbols: _normalize_rope_parameters, BeamConfig, __init__, _validate_layer_schedules
  - `test/registered/e2e/models/test_beam_10_b200_pd.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: TestBeam10B200PD, setUpClass, rdma_devices_for, wait_server_ready
  - `python/sglang/kernels/ops/layernorm/beam_fused.py` added +232/-0 (232 lines); hunks: -0,0 +1,232; symbols: _fused_sandwich_residual_rmsnorm_kernel, fused_sandwich_residual_rmsnorm, _fused_sandwich_residual_rmsnorm, _rmsnorm_native
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -0,0 +1,1492 @@
+# Copyright 2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/entrypoints/openai/responses_tools/beam.py
@@ -0,0 +1,324 @@
+# SPDX-License-Identifier: Apache-2.0
+"""Translate Responses tools to the flat function tools Beam's template renders:
+namespaced tools under joined names, and shell as Beam's trained bash."""
+import json
+from typing import Union
+from openai.types.responses import ResponseFunctionShellToolCall
diff -- python/sglang/srt/configs/beam.py
@@ -0,0 +1,215 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/beam.py` added +1492/-0; `python/sglang/srt/entrypoints/openai/responses_tools/beam.py` added +324/-0; `python/sglang/srt/configs/beam.py` added +215/-0; `python/sglang/kernels/ops/layernorm/beam_fused.py` added +232/-0; `python/sglang/kernels/ops/elementwise/beam_fused.py` added +137/-0; `python/sglang/srt/parser/beam.py` added +108/-0
  - tests: `test/registered/e2e/models/test_beam_10_b200_pd.py` added +139/-0
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_beam_10_b200_pd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #47619 - [CI] ci: Re-tier CUDA tests across base, extra, nightly, and weekly by importance

- Link: https://github.com/sgl-project/sglang/pull/47619
- Status/date: merged / 2026-11-01
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_beam_10_b200_pd.py`; associated commits `fa5580f6d0e9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 136 files, +211/-260, 1479 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7.
- Code diff details:
  - `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_beam_10_b200_pd.py
@@ -22,7 +22,7 @@
-register_cuda_ci(est_time=800, stage="nightly", runner_config="8-gpu-b200")
+register_cuda_ci(est_time=800, stage="weekly", runner_config="8-gpu-b200")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_beam_10_b200_pd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48264 - [Feat] beam: support LoRA for BF16 and FP8

- Link: https://github.com/sgl-project/sglang/pull/48264
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/beam.py`; associated commits `1ecf89bf9dec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +331/-43, 624 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/beam.py` modified +31/-7 (38 lines); hunks: -514,9 +514,12 @@ def __init__(; -944,9 +947,11 @@ def __init__(; symbols: __init__, BeamForCausalLM, touching `__init__, BeamForCausalLM`.
- Code diff details:
  - `python/sglang/srt/models/beam.py` modified +31/-7 (38 lines); hunks: -514,9 +514,12 @@ def __init__(; -944,9 +947,11 @@ def __init__(; symbols: __init__, BeamForCausalLM
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -514,9 +514,12 @@ def __init__(
-        # paths until their loading and backend contracts are validated.
+        # paths until their loading and backend contracts are validated. LoRA
+        # wraps qkv_proj and gate_proj separately.
-            quant_config is None and config.num_key_value_heads >= self.tp_size
+            quant_config is None
+            and config.num_key_value_heads >= self.tp_size
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/beam.py` modified +31/-7
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/beam.py`, `python/sglang/srt/models/beam.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/beam.py` modified +3/-7 (10 lines); hunks: -78,6 +78,8; -86,13 +88,7; `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +1/-1 (2 lines); hunks: -11,8 +11,8.
- Code diff details:
  - `python/sglang/srt/models/beam.py` modified +3/-7 (10 lines); hunks: -78,6 +78,8; -86,13 +88,7
  - `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +1/-1 (2 lines); hunks: -11,8 +11,8
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -78,6 +78,8 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
+from sglang.srt.layers.utils.layer_list import make_layers
@@ -86,13 +88,7 @@
-from sglang.srt.utils import (
-    add_prefix,
-    is_cuda,
diff -- python/sglang/srt/arg_groups/model_overrides/beam.py
@@ -11,8 +11,8 @@
+from sglang.srt.configs.quant_utils import get_quantization_config
-from sglang.srt.utils.common import get_quantization_config
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/beam.py` modified +3/-7; `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/beam.py`, `python/sglang/srt/arg_groups/model_overrides/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49382 - [Refactor] custom-ar-v2: Share one symmetric workspace per group

- Link: https://github.com/sgl-project/sglang/pull/49382
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/beam.py`; associated commits `410e64bb847a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +1463/-879, 3831 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/beam.py` modified +35/-41 (76 lines); hunks: -173,6 +173,30 @@ def _torch_compile_forward(self, num_tokens: int):; -949,7 +973,7 @@ def __init__(; symbols: _torch_compile_forward, _request_beam_workspace, __init__, _all_reduce_limits, touching `_torch_compile_forward, _request_beam_workspace, __init__`.
- Code diff details:
  - `python/sglang/srt/models/beam.py` modified +35/-41 (76 lines); hunks: -173,6 +173,30 @@ def _torch_compile_forward(self, num_tokens: int):; -949,7 +973,7 @@ def __init__(; symbols: _torch_compile_forward, _request_beam_workspace, __init__, _all_reduce_limits
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -173,6 +173,30 @@ def _torch_compile_forward(self, num_tokens: int):
+# Most rows a fused TP boundary stages (`_all_reduce_limits` caps every arch at 64).
+_BEAM_AR_MAX_TOKENS = 64
+def _request_beam_workspace(hidden_size: int):
+    """Declare the push slots of the fused TP boundaries on the TP group's workspace."""
+    if not _is_cuda or hidden_size != 5120 or not torch.cuda.is_available():
+        return None
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/beam.py` modified +35/-41
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50510 - [CI] disaggregation: Drop sglang-router from CUDA CI and the NPU PD tests

- Link: https://github.com/sgl-project/sglang/pull/50510
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_beam_10_b200_pd.py`; associated commits `fdd71fe520da`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +15/-480, 568 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +0/-1 (1 lines); hunks: -90,7 +90,6 @@ def tearDownClass(cls):; symbols: tearDownClass, flush_cache_for_spec_benchmark, touching `tearDownClass, flush_cache_for_spec_benchmark`.
- Code diff details:
  - `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +0/-1 (1 lines); hunks: -90,7 +90,6 @@ def tearDownClass(cls):; symbols: tearDownClass, flush_cache_for_spec_benchmark
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_beam_10_b200_pd.py
@@ -90,7 +90,6 @@ def tearDownClass(cls):
-        # The mini-LB does not expose flush_cache. Clear both worker caches.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +0/-1
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_beam_10_b200_pd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #46401 - [Feat] [NVIDIA] beam: Add the SM103 single-token BF16 MoE kernel

- Link: https://github.com/sgl-project/sglang/pull/46401
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/moe/beam_decode_gemv.py`; associated commits `fb60c2977204`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +195/-20, 255 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/moe/beam_decode_gemv.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: _gate_up_gemv_kernel, _down_gemv_kernel, beam_decode_gemv, touching `_gate_up_gemv_kernel, _down_gemv_kernel, beam_decode_gemv`.
- Code diff details:
  - `python/sglang/kernels/ops/moe/beam_decode_gemv.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: _gate_up_gemv_kernel, _down_gemv_kernel, beam_decode_gemv
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/moe/beam_decode_gemv.py
@@ -0,0 +1,156 @@
+# SPDX-License-Identifier: Apache-2.0
+"""SM103 single-token Beam MoE with weighted expert outputs.
+Gate/up and activation retain BF16 rounding boundaries. The down projection
+multiplies FP32 routing coefficients before rounding to BF16. The caller owns
+expert reduction, routed scaling and TP communication. Vector reductions use
+a different FP32 summation order from the tensor-core reference.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/moe/beam_decode_gemv.py` added +156/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/moe/beam_decode_gemv.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51688 - [Perf] beam: Use the tiny FP32 router GEMM for NVFP4 checkpoints

- Link: https://github.com/sgl-project/sglang/pull/51688
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/beam.py`; associated commits `a8ac86595c72`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-2, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/beam.py` modified +2/-2 (4 lines); hunks: -397,8 +397,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/beam.py` modified +2/-2 (4 lines); hunks: -397,8 +397,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -397,8 +397,8 @@ def __init__(
-            # Full-model validation covers the BF16 MoE runner.
-            and quant_config is None
+            # Full-model validation covers BF16 and ModelOpt NVFP4 checkpoints.
+            and quant_scheme in ("bf16", "nvfp4")
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/beam.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52087 - [Refactor] comm: Unify the fused all-reduce kernels into push / pull templates

- Link: https://github.com/sgl-project/sglang/pull/52087
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/beam.py`; associated commits `352956dc34f6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 66 files, +4842/-4523, 10341 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/beam.py` modified +4/-6 (10 lines); hunks: -43,6 +43,7; -830,7 +831,7 @@ def forward_fused(; symbols: forward_fused, _boundary, touching `forward_fused, _boundary`.
- Code diff details:
  - `python/sglang/srt/models/beam.py` modified +4/-6 (10 lines); hunks: -43,6 +43,7; -830,7 +831,7 @@ def forward_fused(; symbols: forward_fused, _boundary
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -43,6 +43,7 @@
+from sglang.srt.layers.communication import ar_fusion
@@ -830,7 +831,7 @@ def forward_fused(
-        `*_beam_ar_comm` fuses the all-reduce and norm in `beam_all_reduce_norm`
+        `*_beam_ar_comm` fuses the all-reduce and norm in `all_reduce_sandwich_norm`
@@ -900,11 +901,7 @@ def _boundary(
-            from sglang.kernels.ops.communication.beam_all_reduce import (
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/beam.py` modified +4/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51923 - [Feat] lora: Resolve the default MoE runner for expert LoRA adapters (7/9)

- Link: https://github.com/sgl-project/sglang/pull/51923
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/beam.py`; associated commits `227e065e10e0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +507/-132, 885 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/beam.py` modified +17/-16 (33 lines); hunks: -290,9 +290,10 @@ def __init__(; -305,14 +306,11 @@ def __init__(; symbols: __init__, get_beam_quantization, get_beam_supported_moe_runners, touching `__init__, get_beam_quantization, get_beam_supported_moe_runners`.
- Code diff details:
  - `python/sglang/srt/models/beam.py` modified +17/-16 (33 lines); hunks: -290,9 +290,10 @@ def __init__(; -305,14 +306,11 @@ def __init__(; symbols: __init__, get_beam_quantization, get_beam_supported_moe_runners
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -290,9 +290,10 @@ def __init__(
+        a2a_backend = get_moe_a2a_backend()
-        if get_moe_a2a_backend().is_flashinfer_megamoe():
+        if a2a_backend.is_flashinfer_megamoe():
@@ -305,14 +306,11 @@ def __init__(
-        elif (
-            backend.value not in supported_runners
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/beam.py` modified +17/-16
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52910 - [Feat] [NVIDIA] beam: Serve NVFP4 Beam on RTX PRO 6000 (SM120)

- Link: https://github.com/sgl-project/sglang/pull/52910
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/beam.py`, `python/sglang/srt/models/beam.py`; associated commits `2b71d22d6a0a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +357/-22, 539 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/beam.py` modified +22/-5 (27 lines); hunks: -67,6 +67,7; -88,7 +89,13; symbols: _request_beam_workspace, GPUs, __init__, _forward_mlp, touching `_request_beam_workspace, GPUs, __init__`; `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +43/-8 (51 lines); hunks: -21,25 +21,60; symbols: _beam_overrides, touching `_beam_overrides`.
- Code diff details:
  - `python/sglang/srt/models/beam.py` modified +22/-5 (27 lines); hunks: -67,6 +67,7; -88,7 +89,13; symbols: _request_beam_workspace, GPUs, __init__, _forward_mlp
  - `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +43/-8 (51 lines); hunks: -21,25 +21,60; symbols: _beam_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -67,6 +67,7 @@
+    should_use_flashinfer_cutlass_moe_fp4_allgather,
@@ -88,7 +89,13 @@
-from sglang.srt.runtime_context import get_exec, get_forward, get_lora, get_parallel
+from sglang.srt.runtime_context import (
+    get_exec,
+    get_forward,
diff -- python/sglang/srt/arg_groups/model_overrides/beam.py
@@ -21,25 +21,60 @@
+    if get_platform().is_sm120 and cfg.kv_cache_dtype == "nvfp4":
+        raise ValueError(
+            "Beam does not support --kv-cache-dtype nvfp4 on SM120: trtllm_mha "
+            "prefills an NVFP4 KV cache only on SM100, and Beam's hybrid SWA "
+            "KV pool cannot allocate NVFP4 buffers for FlashInfer prefill. "
+            "Use --kv-cache-dtype fp8_e4m3."
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/beam.py` modified +22/-5; `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +43/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/beam.py`, `python/sglang/srt/arg_groups/model_overrides/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- Link: https://github.com/sgl-project/sglang/pull/55842
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/beam.py`; associated commits `a64280166190`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 57 files, +854/-1102, 2985 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/beam.py` modified +1/-1 (2 lines); hunks: -73,6 +73,7; -88,7 +89,6.
- Code diff details:
  - `python/sglang/srt/models/beam.py` modified +1/-1 (2 lines); hunks: -73,6 +73,7; -88,7 +89,6
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -73,6 +73,7 @@
+from sglang.srt.layers.qk_norm import apply_qk_norm
@@ -88,7 +89,6 @@
-from sglang.srt.models.utils import apply_qk_norm
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/beam.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54787 - [Feat] model/ergo: Add explicit all-reduce EP, BF16 router GEMM, and breakable prefill CUDA graphs

- Link: https://github.com/sgl-project/sglang/pull/54787
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/beam.py`; associated commits `900b5d7b0028`
- Generated inventory (not a manual audit): GitHub files API, 22 files, +690/-95, 1113 patch lines available.

- `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +1/-1 (2 lines); hunks: -64,7 +64,7 @@ def _beam_overrides(server_args: Any, hf_config: Any) -> dict:; symbols: _beam_overrides

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/beam.py
@@ -64,7 +64,7 @@ def _beam_overrides(server_args: Any, hf_config: Any) -> dict:
-        and cfg.moe_a2a_backend == "none"
+        and cfg.moe_a2a_backend in (None, "none")
```

### PR #57823 - [Feat] models: Add BeamForTokenClassification for Iris Content Guard

- Link: https://github.com/sgl-project/sglang/pull/57823
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/beam.py`, `python/sglang/srt/models/beam.py`; associated commits `d0292adbdb40`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +637/-51, 869 patch lines available.

- `python/sglang/srt/models/beam.py` modified +125/-33 (158 lines); hunks: -50,6 +50,7; -73,6 +74,7; symbols: __init__, load_weights, BeamForTokenClassification
- `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +2/-2 (4 lines); hunks: -1,6 +1,6; -17,7 +17,7; symbols: _beam_overrides

```diff
diff -- python/sglang/srt/models/beam.py
@@ -50,6 +50,7 @@
+    require_mlp_sync,
@@ -73,6 +74,7 @@
+from sglang.srt.layers.pooler import EmbeddingPoolerOutput
@@ -88,6 +90,7 @@
+from sglang.srt.model_executor.forward_mode import ForwardMode
@@ -937,6 +940,38 @@ def __init__(
diff -- python/sglang/srt/arg_groups/model_overrides/beam.py
@@ -1,6 +1,6 @@
-Architectures: BeamForCausalLM.
+Architectures: BeamForCausalLM, BeamForTokenClassification.
@@ -17,7 +17,7 @@
-@_register_for("BeamForCausalLM")
+@_register_for("BeamForCausalLM", "BeamForTokenClassification")
```

### PR #38024 - [Feat] PD: Make option for custom mem pool generic (backend agnostic)

- Link: https://github.com/sgl-project/sglang/pull/38024
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_beam_10_b200_pd.py`; associated commits `0aae3d710b61`
- Generated inventory (not a manual audit): GitHub files API, 43 files, +110/-97, 850 patch lines available.

- `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +1/-1 (2 lines); hunks: -30,7 +30,7
- `python/sglang/srt/environ.py` modified +6/-3 (9 lines); hunks: -1085,7 +1085,10 @@ class Envs:; -3144,8 +3147,8 @@ def apply(self, old_name: str):; symbols: Envs, apply
- `python/sglang/srt/mem_cache/utils.py` modified +3/-4 (7 lines); hunks: -78,12 +78,11 @@ def maybe_init_custom_mem_pool(; symbols: maybe_init_custom_mem_pool
- `python/sglang/srt/disaggregation/mooncake/utils.py` modified +3/-3 (6 lines); hunks: -46,10 +46,10 @@ def _validate_efa_allocator_compatibility(; -136,7 +136,7 @@ def check_mooncake_custom_mem_pool_enabled() -> Tuple[bool,...; symbols: _validate_efa_allocator_compatibility, check_mooncake_custom_mem_pool_enabled
- `python/sglang/srt/arg_groups/validation_hook.py` modified +1/-2 (3 lines); hunks: -627,8 +627,7 @@ def check_server_args(server_args: Any):; symbols: check_server_args
- `python/sglang/srt/arg_groups/auto_kv_sizing.py` modified +1/-1 (2 lines); hunks: -134,7 +134,7 @@ def _inputs_from(server_args: Any) -> AutoKVSizingInputs:; symbols: _inputs_from
- `python/sglang/srt/disaggregation/common/staging_handler.py` modified +1/-1 (2 lines); hunks: -831,7 +831,7 @@ def _get_custom_mem_pool(device: str):; symbols: _get_custom_mem_pool
- `python/sglang/srt/disaggregation/utils.py` modified +1/-1 (2 lines); hunks: -838,7 +838,7 @@ def metadata_buffer_device(custom_mem_pool=None) -> str:; symbols: metadata_buffer_device

```diff
diff -- test/registered/e2e/models/test_beam_10_b200_pd.py
@@ -30,7 +30,7 @@
-    "SGLANG_MOONCAKE_CUSTOM_MEM_POOL": "INTRA_NODE_NVLINK",
+    "SGLANG_CUSTOM_MEM_POOL": "INTRA_NODE_NVLINK",
diff -- python/sglang/srt/environ.py
@@ -1085,7 +1085,10 @@ class Envs:
-    SGLANG_MOONCAKE_CUSTOM_MEM_POOL = EnvStr(None)
+    # KV-cache allocator for PD transfer; shared by the Mooncake and NIXL backends.
+    SGLANG_CUSTOM_MEM_POOL = EnvStrWithAlias(
+        None, deprecated_name="SGLANG_MOONCAKE_CUSTOM_MEM_POOL"
+    )
@@ -3144,8 +3147,8 @@ def apply(self, old_name: str):
diff -- python/sglang/srt/mem_cache/utils.py
@@ -78,12 +78,11 @@ def maybe_init_custom_mem_pool(
-    enable_custom_mem_pool = (
-        True if envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL.get() is not None else False
-    )
+    enable_custom_mem_pool = envs.SGLANG_CUSTOM_MEM_POOL.get() is not None
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
