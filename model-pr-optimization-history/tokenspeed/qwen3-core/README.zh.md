# TokenSpeed Qwen3 Core 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `python/tokenspeed/runtime/configs/qwen3_moe_config.py` | [#181](https://github.com/lightseekorg/tokenspeed/pull/181) |
| `python/tokenspeed/runtime/models/qwen3.py` | [#80](https://github.com/lightseekorg/tokenspeed/pull/80), [#81](https://github.com/lightseekorg/tokenspeed/pull/81), [#1281](https://github.com/lightseekorg/tokenspeed/pull/1281), [#3131](https://github.com/lightseekorg/tokenspeed/pull/3131), [#3175](https://github.com/lightseekorg/tokenspeed/pull/3175), [#3192](https://github.com/lightseekorg/tokenspeed/pull/3192) |
| `python/tokenspeed/runtime/models/qwen3_moe.py` | [#181](https://github.com/lightseekorg/tokenspeed/pull/181), [#1713](https://github.com/lightseekorg/tokenspeed/pull/1713), [#3131](https://github.com/lightseekorg/tokenspeed/pull/3131), [#3192](https://github.com/lightseekorg/tokenspeed/pull/3192) |
| `test/runtime/models/test_qwen3_moe_models.py` | [#181](https://github.com/lightseekorg/tokenspeed/pull/181), [#3192](https://github.com/lightseekorg/tokenspeed/pull/3192) |

## PR 覆盖总览

- Git 时间线核对至 [8573652c428e](https://github.com/lightseekorg/tokenspeed/commit/8573652c428e41d8c5c735fe502534092c20108c)（2026-12-08）
- git 追溯 PR 数: 8
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 8
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-05-11 | [#80](https://github.com/lightseekorg/tokenspeed/pull/80) | merged | fix(qwen3): plumb tensor-parallel info through MLP layers | `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-05-19 | [#181](https://github.com/lightseekorg/tokenspeed/pull/181) | merged | feat(qwen3): add Qwen3 MoE causal LM support | `python/tokenspeed/runtime/models/qwen3_moe.py`, `test/runtime/models/test_qwen3_moe_models.py`, `python/tokenspeed/runtime/configs/qwen3_moe_config.py` |
| 2026-05-19 | [#81](https://github.com/lightseekorg/tokenspeed/pull/81) | merged | perf(qwen3): cut H100 decode kernel time -8% with fused stride-aware kernels | `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-08-29 | [#1281](https://github.com/lightseekorg/tokenspeed/pull/1281) | merged | feat(npu): support qwen3-0.6B on ascend | `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-09-22 | [#1713](https://github.com/lightseekorg/tokenspeed/pull/1713) | merged | fix(qwen3.5 moe): shard Qwen shared experts over the MoE reduction group | `python/tokenspeed/runtime/models/qwen3_moe.py` |
| 2026-11-07 | [#3131](https://github.com/lightseekorg/tokenspeed/pull/3131) | merged | refactor(models): load Llama, Qwen3 and Qwen3-MoE weights through BaseCausalLM | `python/tokenspeed/runtime/models/qwen3_moe.py`, `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-11-08 | [#3175](https://github.com/lightseekorg/tokenspeed/pull/3175) | merged | refactor(models): load Qwen3-Omni through the shared causal-LM loader | `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-11-08 | [#3192](https://github.com/lightseekorg/tokenspeed/pull/3192) | merged | refactor(models): run Qwen3 and Qwen3-MoE on the shared decoder layer | `python/tokenspeed/runtime/models/qwen3.py`, `python/tokenspeed/runtime/models/qwen3_moe.py`, `test/runtime/models/test_qwen3_moe_models.py` |

## 逐 PR diff 审计卡

### PR #80 - fix(qwen3): plumb tensor-parallel info through MLP layers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/80
- 状态/时间: merged / 2026-05-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/qwen3.py`；关联提交 `023b706bf893`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+15/-3，可读 patch 67 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/qwen3.py` modified +15/-3 (18 lines); hunks: -61,20 +61,29 @@ def __init__(; -253,6 +262,9 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +15/-3 (18 lines); hunks: -61,20 +61,29 @@ def __init__(; -253,6 +262,9 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -61,20 +61,29 @@ def __init__(
+        tp_rank: int | None = None,
+        tp_size: int | None = None,
+        tp_group: tuple[int, ...] | None = None,
+            tp_rank=tp_rank,
+            tp_size=tp_size,
+            tp_group=tp_group,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +15/-3
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/qwen3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #181 - feat(qwen3): add Qwen3 MoE causal LM support

- 链接: https://github.com/lightseekorg/tokenspeed/pull/181
- 状态/时间: merged / 2026-05-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/qwen3_moe_config.py`, `python/tokenspeed/runtime/models/qwen3_moe.py`, `test/runtime/models/test_qwen3_moe_models.py`；关联提交 `0db115ff6004`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+610/-0，可读 patch 645 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/qwen3_moe.py` added +309/-0 (309 lines); hunks: -0,0 +1,309; symbols: Qwen3MoeDecoderLayer, __init__, forward, forward_mlp，涉及 `Qwen3MoeDecoderLayer, __init__, forward`；`test/runtime/models/test_qwen3_moe_models.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: _tiny_qwen3_moe_config, _single_rank_mapping, _ep_rank_mapping, TestQwen3MoeConfig，涉及 `_tiny_qwen3_moe_config, _single_rank_mapping, _ep_rank_mapping`；`python/tokenspeed/runtime/configs/qwen3_moe_config.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: Qwen3MoeConfig, __init__，涉及 `Qwen3MoeConfig, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/qwen3_moe.py` added +309/-0 (309 lines); hunks: -0,0 +1,309; symbols: Qwen3MoeDecoderLayer, __init__, forward, forward_mlp
  - `test/runtime/models/test_qwen3_moe_models.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: _tiny_qwen3_moe_config, _single_rank_mapping, _ep_rank_mapping, TestQwen3MoeConfig
  - `python/tokenspeed/runtime/configs/qwen3_moe_config.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: Qwen3MoeConfig, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/qwen3_moe.py
@@ -0,0 +1,309 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_qwen3_moe_models.py
@@ -0,0 +1,223 @@
+import json
+import unittest
+import torch
+from torch import nn
+from tokenspeed.runtime.configs.qwen3_moe_config import Qwen3MoeConfig
+from tokenspeed.runtime.distributed.mapping import Mapping
diff -- python/tokenspeed/runtime/configs/qwen3_moe_config.py
@@ -0,0 +1,56 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/qwen3_moe.py` added +309/-0; `python/tokenspeed/runtime/configs/qwen3_moe_config.py` added +56/-0
  - tests: `test/runtime/models/test_qwen3_moe_models.py` added +223/-0
- 验证与风险: diff 自带测试面 `test/runtime/models/test_qwen3_moe_models.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #81 - perf(qwen3): cut H100 decode kernel time -8% with fused stride-aware kernels

- 链接: https://github.com/lightseekorg/tokenspeed/pull/81
- 状态/时间: merged / 2026-05-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/qwen3.py`；关联提交 `bc3398665502`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+317/-22，可读 patch 499 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/qwen3.py` modified +8/-7 (15 lines); hunks: -26,6 +26,7; -187,13 +188,13 @@ def __init__(; symbols: __init__, _apply_qk_norm, _rotate_half，涉及 `__init__, _apply_qk_norm, _rotate_half`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +8/-7 (15 lines); hunks: -26,6 +26,7; -187,13 +188,13 @@ def __init__(; symbols: __init__, _apply_qk_norm, _rotate_half
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -26,6 +26,7 @@
+from tokenspeed_kernel.ops.layernorm.triton import qk_rmsnorm
@@ -187,13 +188,13 @@ def __init__(
-        q_by_head = q.reshape(-1, self.head_dim)
-        q_by_head = self.q_norm(q_by_head)
-        q = q_by_head.view(q.shape)
-        k_by_head = k.reshape(-1, self.head_dim)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +8/-7
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/qwen3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1281 - feat(npu): support qwen3-0.6B on ascend

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1281
- 状态/时间: merged / 2026-08-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/qwen3.py`；关联提交 `c006baf2dc07`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 55 个文件，+2339/-138，可读 patch 3091 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/qwen3.py` modified +2/-1 (3 lines); hunks: -26,7 +26,7; -180,6 +180,7 @@ def __init__(; symbols: __init__, _apply_qk_norm，涉及 `__init__, _apply_qk_norm`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +2/-1 (3 lines); hunks: -26,7 +26,7; -180,6 +180,7 @@ def __init__(; symbols: __init__, _apply_qk_norm
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -26,7 +26,7 @@
-from tokenspeed_kernel.ops.layernorm.triton import qk_rmsnorm
+from tokenspeed_kernel.ops.layernorm import qk_rmsnorm
@@ -180,6 +180,7 @@ def __init__(
+            group_id=config.layer_types[layer_id],
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +2/-1
- 验证与风险: diff 自带测试面 `test/ci_system/install_triton_ascend.sh`, `test/ci_system/verify_triton_ascend.py`, `test/runtime/distributed/test_hccl_backend.py`, `test/runtime/layers/test_npu_attention_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1713 - fix(qwen3.5 moe): shard Qwen shared experts over the MoE reduction group

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1713
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/qwen3_moe.py`；关联提交 `0722ff403d8b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+88/-1，可读 patch 169 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/qwen3_moe.py` modified +1/-0 (1 lines); hunks: -77,6 +77,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/qwen3_moe.py` modified +1/-0 (1 lines); hunks: -77,6 +77,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/qwen3_moe.py
@@ -77,6 +77,7 @@ def __init__(
+                parallelism="dense",
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/qwen3_moe.py` modified +1/-0
- 验证与风险: diff 自带测试面 `test/runtime/models/test_qwen3_5_shared_expert_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3131 - refactor(models): load Llama, Qwen3 and Qwen3-MoE weights through BaseCausalLM

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3131
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/qwen3.py`, `python/tokenspeed/runtime/models/qwen3_moe.py`；关联提交 `7f89a8500a6b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+208/-168，可读 patch 497 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/qwen3_moe.py` modified +4/-67 (71 lines); hunks: -22,8 +22,6; -32,10 +30,10; symbols: forward, Qwen3MoeForCausalLM, load_weights, get_expert_checkpoint_loader，涉及 `forward, Qwen3MoeForCausalLM, load_weights`；`python/tokenspeed/runtime/models/qwen3.py` modified +9/-49 (58 lines); hunks: -43,9 +43,6; -360,59 +357,22 @@ def __init__(; symbols: __init__, get_input_embeddings, load_weights, get_stacked_params_mapping，涉及 `__init__, get_input_embeddings, load_weights`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/qwen3_moe.py` modified +4/-67 (71 lines); hunks: -22,8 +22,6; -32,10 +30,10; symbols: forward, Qwen3MoeForCausalLM, load_weights, get_expert_checkpoint_loader
  - `python/tokenspeed/runtime/models/qwen3.py` modified +9/-49 (58 lines); hunks: -43,9 +43,6; -360,59 +357,22 @@ def __init__(; symbols: __init__, get_input_embeddings, load_weights, get_stacked_params_mapping
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/qwen3_moe.py
@@ -22,8 +22,6 @@
-from collections.abc import Iterable
@@ -32,10 +30,10 @@
+    MoECheckpointLoader,
-from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
@@ -196,30 +194,9 @@ def forward(
-    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -43,9 +43,6 @@
-from tokenspeed.runtime.model_loader.weight_utils import (
-    default_weight_loader,
-)
@@ -360,59 +357,22 @@ def __init__(
-    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
-        stacked_params_mapping = [
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/qwen3_moe.py` modified +4/-67; `python/tokenspeed/runtime/models/qwen3.py` modified +9/-49
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/qwen3_moe.py`, `python/tokenspeed/runtime/models/qwen3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3175 - refactor(models): load Qwen3-Omni through the shared causal-LM loader

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3175
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/qwen3.py`；关联提交 `7c9d0a0e7588`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+209/-112，可读 patch 367 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/qwen3.py` modified +6/-5 (11 lines); hunks: -358,12 +358,13 @@ def get_input_embeddings(self, input_ids: torch.Tensor) ->...; symbols: get_input_embeddings, get_stacked_params_mapping, load_weights，涉及 `get_input_embeddings, get_stacked_params_mapping, load_weights`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +6/-5 (11 lines); hunks: -358,12 +358,13 @@ def get_input_embeddings(self, input_ids: torch.Tensor) ->...; symbols: get_input_embeddings, get_stacked_params_mapping, load_weights
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -358,12 +358,13 @@ def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+        # Dots keep an encoder's fused qkv_proj from matching v_proj.
-            ("qkv_proj", "q_proj", "q"),
-            ("qkv_proj", "k_proj", "k"),
-            ("qkv_proj", "v_proj", "v"),
-            ("gate_up_proj", "gate_proj", 0),
-            ("gate_up_proj", "up_proj", 1),
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +6/-5
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/qwen3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3192 - refactor(models): run Qwen3 and Qwen3-MoE on the shared decoder layer

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3192
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/qwen3.py`, `python/tokenspeed/runtime/models/qwen3_moe.py`, `test/runtime/models/test_qwen3_moe_models.py`；关联提交 `a1007e0f1fe2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+100/-309，可读 patch 548 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/qwen3.py` modified +32/-167 (199 lines); hunks: -30,7 +30,6; -42,11 +41,13; symbols: Qwen3Attention, forward, Qwen3DecoderLayer, __init__，涉及 `Qwen3Attention, forward, Qwen3DecoderLayer`；`python/tokenspeed/runtime/models/qwen3_moe.py` modified +32/-130 (162 lines); hunks: -23,17 +23,14; -48,147 +45,52; symbols: Qwen3MoeDecoderLayer, __init__, is_moe_layer, is_prev_moe_layer，涉及 `Qwen3MoeDecoderLayer, __init__, is_moe_layer`；`test/runtime/models/test_qwen3_moe_models.py` modified +29/-3 (32 lines); hunks: -14,8 +14,8; -29,6 +29,7 @@ def _tiny_qwen3_moe_config() -> Qwen3MoeConfig:; symbols: _tiny_qwen3_moe_config, _single_rank_mapping, test_constructs_sparse_moe_layers_with_comm_manager，涉及 `_tiny_qwen3_moe_config, _single_rank_mapping, test_constructs_sparse_moe_layers_with_comm_manager`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +32/-167 (199 lines); hunks: -30,7 +30,6; -42,11 +41,13; symbols: Qwen3Attention, forward, Qwen3DecoderLayer, __init__
  - `python/tokenspeed/runtime/models/qwen3_moe.py` modified +32/-130 (162 lines); hunks: -23,17 +23,14; -48,147 +45,52; symbols: Qwen3MoeDecoderLayer, __init__, is_moe_layer, is_prev_moe_layer
  - `test/runtime/models/test_qwen3_moe_models.py` modified +29/-3 (32 lines); hunks: -14,8 +14,8; -29,6 +29,7 @@ def _tiny_qwen3_moe_config() -> Qwen3MoeConfig:; symbols: _tiny_qwen3_moe_config, _single_rank_mapping, test_constructs_sparse_moe_layers_with_comm_manager
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -30,7 +30,6 @@
-from tokenspeed.runtime.distributed.comm_ops import all_reduce
@@ -42,11 +41,13 @@
-from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
-from tokenspeed.runtime.models.base import BaseCausalLM
+from tokenspeed.runtime.models.base import (
+    BaseCausalLM,
diff -- python/tokenspeed/runtime/models/qwen3_moe.py
@@ -23,17 +23,14 @@
+from torch import nn
-from tokenspeed.runtime.configs.qwen3_moe_config import Qwen3MoeConfig
-from tokenspeed.runtime.distributed.comm_manager import CommManager
-from tokenspeed.runtime.distributed.mapping import Mapping
-from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
@@ -48,147 +45,52 @@
diff -- test/runtime/models/test_qwen3_moe_models.py
@@ -14,8 +14,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +32/-167; `python/tokenspeed/runtime/models/qwen3_moe.py` modified +32/-130
  - tests: `test/runtime/models/test_qwen3_moe_models.py` modified +29/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_qwen3_moe_models.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
