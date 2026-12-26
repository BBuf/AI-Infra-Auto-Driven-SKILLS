# SGLang Reflection Beam 模型 PR 优化历史

## NVFP4 检查点的小批量 MoE 路由

[Beam 路由 PR #51688](https://github.com/sgl-project/sglang/pull/51688) 于 2026-11-21 UTC 合并。已读完 `models/beam.py` 的全部 15 行 diff，涉及 1 个文件，+2/−2。

ModelOpt NVFP4 量化了专家，路由仍使用 BF16 激活和 FP32 门控权重。因此补丁把原来的检查点判断改成 `and quant_scheme in ("bf16", "nvfp4")`。当前调用方要求 hidden size 为 5120、专家数为 256、CUDA 计算能力主版本为 9 或 10。输入连续、地址按 16 字节对齐且不超过 16 行时才走 `tiny_gemm_bf16`。编译、确定性推理、CPU offload 以及 Torch 算子后端会走其他路径。分析 trace 时应核对每个 rank 的实际行数，较大的 eager 批次可能走 router GEMV 或 BF16x3 cuBLAS。PR 在两种 4×GB300 的部署配置上各做了两次 GSM8K，本次只核对源码。[当前路由与回退分支](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/beam.py#L396-L440)

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `python/sglang/kernels/ops/elementwise/beam_fused.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254) |
| `python/sglang/kernels/ops/layernorm/beam_fused.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254) |
| `python/sglang/kernels/ops/moe/beam_decode_gemv.py` | [#46401](https://github.com/sgl-project/sglang/pull/46401) |
| `python/sglang/srt/arg_groups/model_overrides/beam.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#52910](https://github.com/sgl-project/sglang/pull/52910), [#54787](https://github.com/sgl-project/sglang/pull/54787), [#57823](https://github.com/sgl-project/sglang/pull/57823) |
| `python/sglang/srt/configs/beam.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254) |
| `python/sglang/srt/models/beam.py` | [#45254](https://github.com/sgl-project/sglang/pull/45254), [#48264](https://github.com/sgl-project/sglang/pull/48264), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#49382](https://github.com/sgl-project/sglang/pull/49382), [#51688](https://github.com/sgl-project/sglang/pull/51688), [#51923](https://github.com/sgl-project/sglang/pull/51923), [#52087](https://github.com/sgl-project/sglang/pull/52087), [#52910](https://github.com/sgl-project/sglang/pull/52910), [#55842](https://github.com/sgl-project/sglang/pull/55842), [#57823](https://github.com/sgl-project/sglang/pull/57823) |
| `test/registered/e2e/models/test_beam_10_b200_pd.py` | [#38024](https://github.com/sgl-project/sglang/pull/38024), [#45254](https://github.com/sgl-project/sglang/pull/45254), [#47619](https://github.com/sgl-project/sglang/pull/47619), [#50510](https://github.com/sgl-project/sglang/pull/50510) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 15
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 15
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #45254 - [Feat] kernels: Beam model support

- 链接: https://github.com/sgl-project/sglang/pull/45254
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/elementwise/beam_fused.py`, `python/sglang/kernels/ops/layernorm/beam_fused.py`, `python/sglang/srt/arg_groups/model_overrides/beam.py`, `python/sglang/srt/configs/beam.py`, `python/sglang/srt/models/beam.py` 等 6 个文件；关联提交 `66f79f1a9070`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 83 个文件，+10295/-469，可读 patch 13364 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/beam.py` added +1492/-0 (1492 lines); hunks: -0,0 +1,1492; symbols: compute_ssmax_scale, apply_ssmax, depth_scaled_residual, _can_fuse_qk_norm_rope，涉及 `compute_ssmax_scale, apply_ssmax, depth_scaled_residual`；`python/sglang/srt/entrypoints/openai/responses_tools/beam.py` added +324/-0 (324 lines); hunks: -0,0 +1,324; symbols: ResponseToolChoiceError, flat_namespace_tool_name, flatten_response_tools, response_tool_choice，涉及 `ResponseToolChoiceError, flat_namespace_tool_name, flatten_response_tools`；`python/sglang/srt/configs/beam.py` added +215/-0 (215 lines); hunks: -0,0 +1,215; symbols: _normalize_rope_parameters, BeamConfig, __init__, _validate_layer_schedules，涉及 `_normalize_rope_parameters, BeamConfig, __init__`；`test/registered/e2e/models/test_beam_10_b200_pd.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: TestBeam10B200PD, setUpClass, rdma_devices_for, wait_server_ready，涉及 `TestBeam10B200PD, setUpClass, rdma_devices_for`。
- 代码 diff 细节:
  - `python/sglang/srt/models/beam.py` added +1492/-0 (1492 lines); hunks: -0,0 +1,1492; symbols: compute_ssmax_scale, apply_ssmax, depth_scaled_residual, _can_fuse_qk_norm_rope
  - `python/sglang/srt/entrypoints/openai/responses_tools/beam.py` added +324/-0 (324 lines); hunks: -0,0 +1,324; symbols: ResponseToolChoiceError, flat_namespace_tool_name, flatten_response_tools, response_tool_choice
  - `python/sglang/srt/configs/beam.py` added +215/-0 (215 lines); hunks: -0,0 +1,215; symbols: _normalize_rope_parameters, BeamConfig, __init__, _validate_layer_schedules
  - `test/registered/e2e/models/test_beam_10_b200_pd.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: TestBeam10B200PD, setUpClass, rdma_devices_for, wait_server_ready
  - `python/sglang/kernels/ops/layernorm/beam_fused.py` added +232/-0 (232 lines); hunks: -0,0 +1,232; symbols: _fused_sandwich_residual_rmsnorm_kernel, fused_sandwich_residual_rmsnorm, _fused_sandwich_residual_rmsnorm, _rmsnorm_native
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/beam.py` added +1492/-0; `python/sglang/srt/entrypoints/openai/responses_tools/beam.py` added +324/-0; `python/sglang/srt/configs/beam.py` added +215/-0; `python/sglang/kernels/ops/layernorm/beam_fused.py` added +232/-0; `python/sglang/kernels/ops/elementwise/beam_fused.py` added +137/-0; `python/sglang/srt/parser/beam.py` added +108/-0
  - tests: `test/registered/e2e/models/test_beam_10_b200_pd.py` added +139/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_beam_10_b200_pd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47619 - [CI] ci: Re-tier CUDA tests across base, extra, nightly, and weekly by importance

- 链接: https://github.com/sgl-project/sglang/pull/47619
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_beam_10_b200_pd.py`；关联提交 `fa5580f6d0e9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 136 个文件，+211/-260，可读 patch 1479 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_beam_10_b200_pd.py
@@ -22,7 +22,7 @@
-register_cuda_ci(est_time=800, stage="nightly", runner_config="8-gpu-b200")
+register_cuda_ci(est_time=800, stage="weekly", runner_config="8-gpu-b200")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_beam_10_b200_pd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48264 - [Feat] beam: support LoRA for BF16 and FP8

- 链接: https://github.com/sgl-project/sglang/pull/48264
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/beam.py`；关联提交 `1ecf89bf9dec`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+331/-43，可读 patch 624 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/beam.py` modified +31/-7 (38 lines); hunks: -514,9 +514,12 @@ def __init__(; -944,9 +947,11 @@ def __init__(; symbols: __init__, BeamForCausalLM，涉及 `__init__, BeamForCausalLM`。
- 代码 diff 细节:
  - `python/sglang/srt/models/beam.py` modified +31/-7 (38 lines); hunks: -514,9 +514,12 @@ def __init__(; -944,9 +947,11 @@ def __init__(; symbols: __init__, BeamForCausalLM
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/beam.py` modified +31/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/beam.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/beam.py`, `python/sglang/srt/models/beam.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/beam.py` modified +3/-7 (10 lines); hunks: -78,6 +78,8; -86,13 +88,7；`python/sglang/srt/arg_groups/model_overrides/beam.py` modified +1/-1 (2 lines); hunks: -11,8 +11,8。
- 代码 diff 细节:
  - `python/sglang/srt/models/beam.py` modified +3/-7 (10 lines); hunks: -78,6 +78,8; -86,13 +88,7
  - `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +1/-1 (2 lines); hunks: -11,8 +11,8
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/beam.py` modified +3/-7; `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/beam.py`, `python/sglang/srt/arg_groups/model_overrides/beam.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49382 - [Refactor] custom-ar-v2: Share one symmetric workspace per group

- 链接: https://github.com/sgl-project/sglang/pull/49382
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/beam.py`；关联提交 `410e64bb847a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+1463/-879，可读 patch 3831 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/beam.py` modified +35/-41 (76 lines); hunks: -173,6 +173,30 @@ def _torch_compile_forward(self, num_tokens: int):; -949,7 +973,7 @@ def __init__(; symbols: _torch_compile_forward, _request_beam_workspace, __init__, _all_reduce_limits，涉及 `_torch_compile_forward, _request_beam_workspace, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/beam.py` modified +35/-41 (76 lines); hunks: -173,6 +173,30 @@ def _torch_compile_forward(self, num_tokens: int):; -949,7 +973,7 @@ def __init__(; symbols: _torch_compile_forward, _request_beam_workspace, __init__, _all_reduce_limits
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/beam.py` modified +35/-41
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/beam.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50510 - [CI] disaggregation: Drop sglang-router from CUDA CI and the NPU PD tests

- 链接: https://github.com/sgl-project/sglang/pull/50510
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_beam_10_b200_pd.py`；关联提交 `fdd71fe520da`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+15/-480，可读 patch 568 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +0/-1 (1 lines); hunks: -90,7 +90,6 @@ def tearDownClass(cls):; symbols: tearDownClass, flush_cache_for_spec_benchmark，涉及 `tearDownClass, flush_cache_for_spec_benchmark`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +0/-1 (1 lines); hunks: -90,7 +90,6 @@ def tearDownClass(cls):; symbols: tearDownClass, flush_cache_for_spec_benchmark
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_beam_10_b200_pd.py
@@ -90,7 +90,6 @@ def tearDownClass(cls):
-        # The mini-LB does not expose flush_cache. Clear both worker caches.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_beam_10_b200_pd.py` modified +0/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_beam_10_b200_pd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46401 - [Feat] [NVIDIA] beam: Add the SM103 single-token BF16 MoE kernel

- 链接: https://github.com/sgl-project/sglang/pull/46401
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/moe/beam_decode_gemv.py`；关联提交 `fb60c2977204`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+195/-20，可读 patch 255 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/moe/beam_decode_gemv.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: _gate_up_gemv_kernel, _down_gemv_kernel, beam_decode_gemv，涉及 `_gate_up_gemv_kernel, _down_gemv_kernel, beam_decode_gemv`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/moe/beam_decode_gemv.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: _gate_up_gemv_kernel, _down_gemv_kernel, beam_decode_gemv
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/moe/beam_decode_gemv.py` added +156/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/moe/beam_decode_gemv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51688 - [Perf] beam: Use the tiny FP32 router GEMM for NVFP4 checkpoints

- 链接: https://github.com/sgl-project/sglang/pull/51688
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/beam.py`；关联提交 `a8ac86595c72`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 11 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/beam.py` modified +2/-2 (4 lines); hunks: -397,8 +397,8 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/beam.py` modified +2/-2 (4 lines); hunks: -397,8 +397,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -397,8 +397,8 @@ def __init__(
-            # Full-model validation covers the BF16 MoE runner.
-            and quant_config is None
+            # Full-model validation covers BF16 and ModelOpt NVFP4 checkpoints.
+            and quant_scheme in ("bf16", "nvfp4")
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/beam.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/beam.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52087 - [Refactor] comm: Unify the fused all-reduce kernels into push / pull templates

- 链接: https://github.com/sgl-project/sglang/pull/52087
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/beam.py`；关联提交 `352956dc34f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 66 个文件，+4842/-4523，可读 patch 10341 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/beam.py` modified +4/-6 (10 lines); hunks: -43,6 +43,7; -830,7 +831,7 @@ def forward_fused(; symbols: forward_fused, _boundary，涉及 `forward_fused, _boundary`。
- 代码 diff 细节:
  - `python/sglang/srt/models/beam.py` modified +4/-6 (10 lines); hunks: -43,6 +43,7; -830,7 +831,7 @@ def forward_fused(; symbols: forward_fused, _boundary
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/beam.py` modified +4/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/beam.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51923 - [Feat] lora: Resolve the default MoE runner for expert LoRA adapters (7/9)

- 链接: https://github.com/sgl-project/sglang/pull/51923
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/beam.py`；关联提交 `227e065e10e0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+507/-132，可读 patch 885 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/beam.py` modified +17/-16 (33 lines); hunks: -290,9 +290,10 @@ def __init__(; -305,14 +306,11 @@ def __init__(; symbols: __init__, get_beam_quantization, get_beam_supported_moe_runners，涉及 `__init__, get_beam_quantization, get_beam_supported_moe_runners`。
- 代码 diff 细节:
  - `python/sglang/srt/models/beam.py` modified +17/-16 (33 lines); hunks: -290,9 +290,10 @@ def __init__(; -305,14 +306,11 @@ def __init__(; symbols: __init__, get_beam_quantization, get_beam_supported_moe_runners
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/beam.py` modified +17/-16
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/beam.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52910 - [Feat] [NVIDIA] beam: Serve NVFP4 Beam on RTX PRO 6000 (SM120)

- 链接: https://github.com/sgl-project/sglang/pull/52910
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/beam.py`, `python/sglang/srt/models/beam.py`；关联提交 `2b71d22d6a0a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+357/-22，可读 patch 539 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/beam.py` modified +22/-5 (27 lines); hunks: -67,6 +67,7; -88,7 +89,13; symbols: _request_beam_workspace, GPUs, __init__, _forward_mlp，涉及 `_request_beam_workspace, GPUs, __init__`；`python/sglang/srt/arg_groups/model_overrides/beam.py` modified +43/-8 (51 lines); hunks: -21,25 +21,60; symbols: _beam_overrides，涉及 `_beam_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/models/beam.py` modified +22/-5 (27 lines); hunks: -67,6 +67,7; -88,7 +89,13; symbols: _request_beam_workspace, GPUs, __init__, _forward_mlp
  - `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +43/-8 (51 lines); hunks: -21,25 +21,60; symbols: _beam_overrides
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/beam.py` modified +22/-5; `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +43/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/beam.py`, `python/sglang/srt/arg_groups/model_overrides/beam.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- 链接: https://github.com/sgl-project/sglang/pull/55842
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/beam.py`；关联提交 `a64280166190`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 57 个文件，+854/-1102，可读 patch 2985 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/beam.py` modified +1/-1 (2 lines); hunks: -73,6 +73,7; -88,7 +89,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/beam.py` modified +1/-1 (2 lines); hunks: -73,6 +73,7; -88,7 +89,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/beam.py
@@ -73,6 +73,7 @@
+from sglang.srt.layers.qk_norm import apply_qk_norm
@@ -88,7 +89,6 @@
-from sglang.srt.models.utils import apply_qk_norm
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/beam.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/beam.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54787 - [Feat] model/ergo: Add explicit all-reduce EP, BF16 router GEMM, and breakable prefill CUDA graphs

- 链接: https://github.com/sgl-project/sglang/pull/54787
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/beam.py`；关联提交 `900b5d7b0028`
- 自动提取（不是人工审计）: GitHub files API，22 个文件，+690/-95，可读补丁 1113 行。

- `python/sglang/srt/arg_groups/model_overrides/beam.py` modified +1/-1 (2 lines); hunks: -64,7 +64,7 @@ def _beam_overrides(server_args: Any, hf_config: Any) -> dict:; symbols: _beam_overrides

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/beam.py
@@ -64,7 +64,7 @@ def _beam_overrides(server_args: Any, hf_config: Any) -> dict:
-        and cfg.moe_a2a_backend == "none"
+        and cfg.moe_a2a_backend in (None, "none")
```

### PR #57823 - [Feat] models: Add BeamForTokenClassification for Iris Content Guard

- 链接: https://github.com/sgl-project/sglang/pull/57823
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/beam.py`, `python/sglang/srt/models/beam.py`；关联提交 `d0292adbdb40`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+637/-51，可读补丁 869 行。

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

- 链接: https://github.com/sgl-project/sglang/pull/38024
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_beam_10_b200_pd.py`；关联提交 `0aae3d710b61`
- 自动提取（不是人工审计）: GitHub files API，43 个文件，+110/-97，可读补丁 850 行。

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

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
