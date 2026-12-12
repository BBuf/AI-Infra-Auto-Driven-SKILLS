# TensorRT-LLM Laguna 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `tensorrt_llm/_torch/configs/laguna.py` | [#13559](https://github.com/NVIDIA/TensorRT-LLM/pull/13559) |
| `tensorrt_llm/_torch/models/modeling_laguna.py` | [#13559](https://github.com/NVIDIA/TensorRT-LLM/pull/13559), [#14580](https://github.com/NVIDIA/TensorRT-LLM/pull/14580), [#15110](https://github.com/NVIDIA/TensorRT-LLM/pull/15110), [#15666](https://github.com/NVIDIA/TensorRT-LLM/pull/15666), [#16379](https://github.com/NVIDIA/TensorRT-LLM/pull/16379), [#17532](https://github.com/NVIDIA/TensorRT-LLM/pull/17532), [#17918](https://github.com/NVIDIA/TensorRT-LLM/pull/17918), [#17952](https://github.com/NVIDIA/TensorRT-LLM/pull/17952), [#17968](https://github.com/NVIDIA/TensorRT-LLM/pull/17968), [#18018](https://github.com/NVIDIA/TensorRT-LLM/pull/18018), [#20694](https://github.com/NVIDIA/TensorRT-LLM/pull/20694), [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703), ... (14 total) |
| `tests/unittest/_torch/models/checkpoints/laguna/__init__.py` | [#17290](https://github.com/NVIDIA/TensorRT-LLM/pull/17290) |
| `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` | [#15368](https://github.com/NVIDIA/TensorRT-LLM/pull/15368), [#17290](https://github.com/NVIDIA/TensorRT-LLM/pull/17290), [#17532](https://github.com/NVIDIA/TensorRT-LLM/pull/17532), [#17952](https://github.com/NVIDIA/TensorRT-LLM/pull/17952), [#18018](https://github.com/NVIDIA/TensorRT-LLM/pull/18018) |

## PR 覆盖总览

- Git 时间线核对至 [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8)（2026-12-12）
- git 追溯 PR 数: 16
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 16
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-05-21 | [#13559](https://github.com/NVIDIA/TensorRT-LLM/pull/13559) | merged | [None][feat] Add Laguna model support (Poolside Laguna-XS.2) | `tensorrt_llm/_torch/models/modeling_laguna.py`, `tensorrt_llm/_torch/configs/laguna.py` |
| 2026-05-26 | [#14580](https://github.com/NVIDIA/TensorRT-LLM/pull/14580) | merged | [https://nvbugs/6211185][fix] Fix failed GSM8K accuracy tests for LagunaXS on B200/GB200/B300 | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-06-09 | [#15110](https://github.com/NVIDIA/TensorRT-LLM/pull/15110) | merged | [None][feat] Support partial RoPE fusion for Hopper kernels in XQA for Laguna | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-07-03 | [#15368](https://github.com/NVIDIA/TensorRT-LLM/pull/15368) | merged | [None][infra] Improve unit test CI coverage | `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` |
| 2026-07-14 | [#15666](https://github.com/NVIDIA/TensorRT-LLM/pull/15666) | merged | [None][feat] Add Laguna DFlash drafter support | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-08-05 | [#17290](https://github.com/NVIDIA/TensorRT-LLM/pull/17290) | merged | [TRTLLM-13696][test] Part2.2: Migrate CPU only tests - generic, models, disagg | `tests/unittest/_torch/models/checkpoints/laguna/__init__.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`, `tests/unittest/_torch/models/checkpoints/mistral/__init__.py` |
| 2026-08-07 | [#16379](https://github.com/NVIDIA/TensorRT-LLM/pull/16379) | merged | [None][fix] laguna: honour attention_factor as final YaRN scaling coefficient | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-08-16 | [#17532](https://github.com/NVIDIA/TensorRT-LLM/pull/17532) | merged | [TRTLLM-14956][refactor] make MoE implementation selection reproducible | `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` |
| 2026-08-25 | [#18018](https://github.com/NVIDIA/TensorRT-LLM/pull/18018) | merged | [TRTLLM-14958][refactor] separate MoE execution units from complete layers | `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-08-27 | [#17918](https://github.com/NVIDIA/TensorRT-LLM/pull/17918) | merged | [None][feat] laguna: config-driven sqrt-softplus router scoring | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-08-30 | [#17952](https://github.com/NVIDIA/TensorRT-LLM/pull/17952) | merged | [TRTLLM-14843][chore] Establish _torch/moe/ and relocate MoE modules, custom ops, and communication | `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` |
| 2026-09-05 | [#17968](https://github.com/NVIDIA/TensorRT-LLM/pull/17968) | merged | [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-10-23 | [#20741](https://github.com/NVIDIA/TensorRT-LLM/pull/20741) | merged | [TRTLLM-14960][refactor] Give the CUTLASS MoE implementations canonical identities | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-10-28 | [#20694](https://github.com/NVIDIA/TensorRT-LLM/pull/20694) | merged | [None][fix] Load compressed-tensors NVFP4 weights in MiniMax-M3 | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-11-06 | [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703) | merged | [TRTLLM-16725][refactor] BREAKING: Use a string enum for checkpoint formats and simplify checkpoint I/O helpers | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-12-09 | [#22635](https://github.com/NVIDIA/TensorRT-LLM/pull/22635) | merged | [TRTLLM-18000][feat] Accept precomputed prompt_embeds on the PyTorch backend | `tensorrt_llm/_torch/models/modeling_laguna.py` |

## 逐 PR diff 审计卡

### PR #13559 - [None][feat] Add Laguna model support (Poolside Laguna-XS.2)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/13559
- 状态/时间: merged / 2026-05-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/laguna.py`, `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `1921ef17426f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+2013/-28，可读 patch 2245 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` added +683/-0 (683 lines); hunks: -0,0 +1,683; symbols: LagunaGate, __init__, forward, load_weights，涉及 `LagunaGate, __init__, forward`；`tensorrt_llm/_torch/configs/laguna.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: LagunaConfig，涉及 `LagunaConfig`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` added +683/-0 (683 lines); hunks: -0,0 +1,683; symbols: LagunaGate, __init__, forward, load_weights
  - `tensorrt_llm/_torch/configs/laguna.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: LagunaConfig
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -0,0 +1,683 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/configs/laguna.py
@@ -0,0 +1,23 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` added +683/-0; `tensorrt_llm/_torch/configs/laguna.py` added +23/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`, `tensorrt_llm/_torch/configs/laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #14580 - [https://nvbugs/6211185][fix] Fix failed GSM8K accuracy tests for LagunaXS on B200/GB200/B300

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/14580
- 状态/时间: merged / 2026-05-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `92e601cd7695`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+9/-4，可读 patch 48 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-1 (9 lines); hunks: -21,6 +21,7; -247,6 +248,12 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-1 (9 lines); hunks: -21,6 +21,7; -247,6 +248,12 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -21,6 +21,7 @@
+from tensorrt_llm._utils import get_sm_version
@@ -247,6 +248,12 @@ def __init__(
+        # Temporary workaround: Hopper fails without unfused RoPE for Laguna
+        # While Blackwell has issues when RoPE is unfused.
+        # This check is to unblock Blackwell on main while we find proper fixes
+        # https://nvbugs/6211185
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15110 - [None][feat] Support partial RoPE fusion for Hopper kernels in XQA for Laguna

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15110
- 状态/时间: merged / 2026-06-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `3ddef660355b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+312/-104，可读 patch 810 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +0/-8 (8 lines); hunks: -21,7 +21,6; -248,12 +247,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +0/-8 (8 lines); hunks: -21,7 +21,6; -248,12 +247,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -21,7 +21,6 @@
-from tensorrt_llm._utils import get_sm_version
@@ -248,12 +247,6 @@ def __init__(
-        # Temporary workaround: Hopper fails without unfused RoPE for Laguna
-        # While Blackwell has issues when RoPE is unfused.
-        # This check is to unblock Blackwell on main while we find proper fixes
-        # https://nvbugs/6211185
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +0/-8
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15368 - [None][infra] Improve unit test CI coverage

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15368
- 状态/时间: merged / 2026-07-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`；关联提交 `fb0d68be9c8f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+127/-54，可读 patch 802 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` renamed +0/-0 (0 lines)。
- 代码 diff 细节:
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` renamed +0/-0 (0 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` renamed +0/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15666 - [None][feat] Add Laguna DFlash drafter support

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15666
- 状态/时间: merged / 2026-07-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `f665e59a7d65`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+324/-16，可读 patch 519 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +5/-0 (5 lines); hunks: -680,3 +680,8 @@ def handle_special_instance_module(; symbols: handle_special_instance_module, DFlashLagunaHfWeightMapper，涉及 `handle_special_instance_module, DFlashLagunaHfWeightMapper`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +5/-0 (5 lines); hunks: -680,3 +680,8 @@ def handle_special_instance_module(; symbols: handle_special_instance_module, DFlashLagunaHfWeightMapper
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -680,3 +680,8 @@ def handle_special_instance_module(
+@register_mapper("HF", "DFlashLagunaForCausalLM")
+class DFlashLagunaHfWeightMapper(LagunaHfWeightMapper):
+    """The DFlash drafter is a Laguna model; reuse Laguna's weight mapper."""
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17290 - [TRTLLM-13696][test] Part2.2: Migrate CPU only tests - generic, models, disagg

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17290
- 状态/时间: merged / 2026-08-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/models/checkpoints/laguna/__init__.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`；关联提交 `a6aeaff46c19`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 84 个文件，+335/-62，可读 patch 1832 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/models/checkpoints/laguna/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2；`tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-0 (2 lines); hunks: -22,6 +22,8; symbols: _FakeQuantMode, __init__，涉及 `_FakeQuantMode, __init__`；`tests/unittest/_torch/models/checkpoints/mistral/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2。
- 代码 diff 细节:
  - `tests/unittest/_torch/models/checkpoints/laguna/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-0 (2 lines); hunks: -22,6 +22,8; symbols: _FakeQuantMode, __init__
  - `tests/unittest/_torch/models/checkpoints/mistral/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/models/checkpoints/laguna/__init__.py
@@ -0,0 +1,2 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
diff -- tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py
@@ -22,6 +22,8 @@
+pytestmark = pytest.mark.cpu_only
diff -- tests/unittest/_torch/models/checkpoints/mistral/__init__.py
@@ -0,0 +1,2 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/__init__.py` added +2/-0; `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-0; `tests/unittest/_torch/models/checkpoints/mistral/__init__.py` added +2/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/models/checkpoints/laguna/__init__.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`, `tests/unittest/_torch/models/checkpoints/mistral/__init__.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16379 - [None][fix] laguna: honour attention_factor as final YaRN scaling coefficient

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16379
- 状态/时间: merged / 2026-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `57287cec8ccc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+9/-1，可读 patch 24 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +9/-1 (10 lines); hunks: -14,6 +14,7; -304,7 +305,14 @@ def _build_rope_from_flat_dict(config, rp_dict: dict) -> Ro...; symbols: _build_rope_from_flat_dict，涉及 `_build_rope_from_flat_dict`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +9/-1 (10 lines); hunks: -14,6 +14,7; -304,7 +305,14 @@ def _build_rope_from_flat_dict(config, rp_dict: dict) -> Ro...; symbols: _build_rope_from_flat_dict
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -14,6 +14,7 @@
+import math
@@ -304,7 +305,14 @@ def _build_rope_from_flat_dict(config, rp_dict: dict) -> RopeParams:
-                rp.mscale = float(attention_factor)
+                attention_factor = float(attention_factor)
+                # attention_factor is the FINAL YaRN scaling (HF semantics).
+                # create_sinusoidal_positions_yarn applies get_mscale(factor, rp.mscale)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +9/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17532 - [TRTLLM-14956][refactor] make MoE implementation selection reproducible

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17532
- 状态/时间: merged / 2026-08-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`；关联提交 `f75a75b179f2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+2517/-1546，可读 patch 5316 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +15/-2 (17 lines); hunks: -34,7 +34,12; -127,7 +132,15 @@ def __init__(self, model_config, layer_idx, aux_stream_dict):; symbols: __init__，涉及 `__init__`；`tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +3/-2 (5 lines); hunks: -20,6 +20,7; -39,8 +40,8 @@ def has_fp8_block_scales(self):; symbols: has_fp8_block_scales, _FakeMoE, can_implement, __init__，涉及 `has_fp8_block_scales, _FakeMoE, can_implement`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +15/-2 (17 lines); hunks: -34,7 +34,12; -127,7 +132,15 @@ def __init__(self, model_config, layer_idx, aux_stream_dict):; symbols: __init__
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +3/-2 (5 lines); hunks: -20,6 +20,7; -39,8 +40,8 @@ def has_fp8_block_scales(self):; symbols: has_fp8_block_scales, _FakeMoE, can_implement, __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -34,7 +34,12 @@
-from ..modules.fused_moe import MiniMaxM2MoeRoutingMethod, create_moe, get_moe_cls
+from ..modules.fused_moe import (
+    MiniMaxM2MoeRoutingMethod,
+    RoutingMethodType,
+    create_moe,
+    resolve_moe_cls,
diff -- tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py
@@ -20,6 +20,7 @@
+from tensorrt_llm._torch.modules.fused_moe.impl_contract import MoEEligibility
@@ -39,8 +40,8 @@ def has_fp8_block_scales(self):
-    def can_implement(cls, *args, **kwargs):
-        return True, None
+    def can_implement(cls, p, d):
+        return MoEEligibility.ok()
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +15/-2
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +3/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18018 - [TRTLLM-14958][refactor] separate MoE execution units from complete layers

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18018
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`；关联提交 `244c6ea70afb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+605/-304，可读 patch 1738 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +39/-8 (47 lines); hunks: -14,14 +14,20; -38,21 +44,46 @@ def has_fp8_block_scales(self):; symbols: has_fp8_block_scales, _FakeMoE, can_implement，涉及 `has_fp8_block_scales, _FakeMoE, can_implement`；`tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-7 (15 lines); hunks: -15,7 +15,7; -36,12 +36,13; symbols: __init__, _invert_global_scale, is_special_instance_module, handle_special_instance_module，涉及 `__init__, _invert_global_scale, is_special_instance_module`。
- 代码 diff 细节:
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +39/-8 (47 lines); hunks: -14,14 +14,20; -38,21 +44,46 @@ def has_fp8_block_scales(self):; symbols: has_fp8_block_scales, _FakeMoE, can_implement
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-7 (15 lines); hunks: -15,7 +15,7; -36,12 +36,13; symbols: __init__, _invert_global_scale, is_special_instance_module, handle_special_instance_module
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py
@@ -14,14 +14,20 @@
+from typing import Optional
-from tensorrt_llm._torch.modules.fused_moe.impl_contract import MoEEligibility
-from tensorrt_llm._torch.modules.fused_moe.interface import MoE
+from tensorrt_llm._torch.modules.fused_moe.impl_base import MoEImplBase
+from tensorrt_llm._torch.modules.fused_moe.impl_contract import (
+    MoEDeployment,
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -15,7 +15,7 @@
-from typing import Dict, List, Optional, Type
+from typing import Dict, List, Optional
@@ -36,12 +36,13 @@
+    MoEImplClass,
-from ..modules.fused_moe.interface import MoE, MoEWeightLoadingMode
-from ..modules.fused_moe.interface import MoE as MoEInterface
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +39/-8
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-7
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17918 - [None][feat] laguna: config-driven sqrt-softplus router scoring

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17918
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `c110d1dc2b19`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+44/-4，可读 patch 108 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +17/-2 (19 lines); hunks: -38,6 +38,7; -59,7 +60,8; symbols: LagunaGate, __init__, load_weights, routing_method，涉及 `LagunaGate, __init__, load_weights`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +17/-2 (19 lines); hunks: -38,6 +38,7; -59,7 +60,8; symbols: LagunaGate, __init__, load_weights, routing_method
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -38,6 +38,7 @@
+    SqrtSoftplusMoeRoutingMethod,
@@ -59,7 +60,8 @@
-    """Sigmoid router with e_score_correction_bias (MiniMaxM2 routing)."""
+    """Router with e_score_correction_bias and config-driven scoring: "sigmoid"
+    (MiniMaxM2 routing) or "sqrtsoftplus" (DeepSeek-V4-style sqrt-softplus)."""
@@ -68,10 +70,17 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +17/-2
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17952 - [TRTLLM-14843][chore] Establish _torch/moe/ and relocate MoE modules, custom ops, and communication

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17952
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`；关联提交 `c5c985c4a15d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 198 个文件，+870/-848，可读 patch 4282 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +7/-7 (14 lines); hunks: -34,20 +34,20；`tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-2 (4 lines); hunks: -21,8 +21,8。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +7/-7 (14 lines); hunks: -34,20 +34,20
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-2 (4 lines); hunks: -21,8 +21,8
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -34,20 +34,20 @@
-from ..modules.fused_moe import (
+from ..modules.gated_mlp import GatedMLP
+from ..modules.linear import Linear, TensorParallelMode
+from ..modules.qk_norm_attention import QKNormRoPEAttention
+from ..modules.rms_norm import RMSNorm
+from ..moe.fused_moe import (
diff -- tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py
@@ -21,8 +21,8 @@
-from tensorrt_llm._torch.modules.fused_moe.impl_base import MoEImplBase
-from tensorrt_llm._torch.modules.fused_moe.impl_contract import (
+from tensorrt_llm._torch.moe.fused_moe.impl_base import MoEImplBase
+from tensorrt_llm._torch.moe.fused_moe.impl_contract import (
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +7/-7
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17968 - [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17968
- 状态/时间: merged / 2026-09-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `a56ec2039670`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 336 个文件，+1079/-925，可读 patch 5855 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +4/-4 (8 lines); hunks: -24,19 +24,19。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +4/-4 (8 lines); hunks: -24,19 +24,19
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -24,19 +24,19 @@
-from ..attention_backend import AttentionMetadata
-from ..attention_backend.interface import (
+from ..attention.attention import _helix_cp_allgather_input, _helix_cp_output_projection
+from ..attention.backends import AttentionMetadata
+from ..attention.backends.interface import (
+from ..attention.qk_norm_attention import QKNormRoPEAttention
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +4/-4
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20741 - [TRTLLM-14960][refactor] Give the CUTLASS MoE implementations canonical identities

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20741
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `9f445c2a865f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 75 个文件，+5052/-2890，可读 patch 10144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +12/-1 (13 lines); hunks: -52,7 +52,12; -142,19 +147,24 @@ def __init__(self, model_config, layer_idx, aux_stream_dict):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +12/-1 (13 lines); hunks: -52,7 +52,12; -142,19 +147,24 @@ def __init__(self, model_config, layer_idx, aux_stream_dict):; symbols: __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -52,7 +52,12 @@
-from .modeling_utils import DecoderModel, register_auto_model, register_mapper
+from .modeling_utils import (
+    DecoderModel,
+    moe_experts_quant_config,
+    register_auto_model,
+    register_mapper,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +12/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20694 - [None][fix] Load compressed-tensors NVFP4 weights in MiniMax-M3

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20694
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `1f9b707232c1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+294/-56，可读 patch 428 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-53 (55 lines); hunks: -50,7 +50,7; -637,59 +637,8 @@ def preprocess_weights(self, weights: dict) -> dict:; symbols: preprocess_weights, _invert_global_scale，涉及 `preprocess_weights, _invert_global_scale`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-53 (55 lines); hunks: -50,7 +50,7; -637,59 +637,8 @@ def preprocess_weights(self, weights: dict) -> dict:; symbols: preprocess_weights, _invert_global_scale
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -50,7 +50,7 @@
-from .checkpoints.hf.weight_mapper import HfWeightMapper
+from .checkpoints.hf.weight_mapper import HfWeightMapper, convert_compressed_tensors_nvfp4_weights
@@ -637,59 +637,8 @@ def preprocess_weights(self, weights: dict) -> dict:
-        # Translate llm-compressor "compressed-tensors" NVFP4 naming into what
-        # TRT-LLM's NVFP4 linear / MoE loaders expect. llm-compressor stores
-        #   weight_packed        (uint8, packed FP4)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-53
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20703 - [TRTLLM-16725][refactor] BREAKING: Use a string enum for checkpoint formats and simplify checkpoint I/O helpers

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20703
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `14365676e684`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+408/-181，可读 patch 1649 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +3/-2 (5 lines); hunks: -22,6 +22,7; -627,7 +628,7 @@ def load_weights(; symbols: load_weights, LagunaHfWeightMapper, preprocess_weights, handle_special_instance_module，涉及 `load_weights, LagunaHfWeightMapper, preprocess_weights`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +3/-2 (5 lines); hunks: -22,6 +22,7; -627,7 +628,7 @@ def load_weights(; symbols: load_weights, LagunaHfWeightMapper, preprocess_weights, handle_special_instance_module
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -22,6 +22,7 @@
+from tensorrt_llm.checkpoint_format import CheckpointFormat
@@ -627,7 +628,7 @@ def load_weights(
-@register_mapper("HF", "LagunaForCausalLM")
+@register_mapper(CheckpointFormat.HF, "LagunaForCausalLM")
@@ -679,6 +680,6 @@ def handle_special_instance_module(
-@register_mapper("HF", "DFlashLagunaForCausalLM")
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22635 - [TRTLLM-18000][feat] Accept precomputed prompt_embeds on the PyTorch backend

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22635
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_laguna.py`；关联提交 `e64b2cf2ce54`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+3671/-114，可读 patch 5051 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-0 (2 lines); hunks: -602,6 +602,8 @@ def forward(; symbols: forward, LagunaForCausalLM, __init__，涉及 `forward, LagunaForCausalLM, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-0 (2 lines); hunks: -602,6 +602,8 @@ def forward(; symbols: forward, LagunaForCausalLM, __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -602,6 +602,8 @@ def forward(
+    supports_prompt_embeds = True
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_laguna.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
