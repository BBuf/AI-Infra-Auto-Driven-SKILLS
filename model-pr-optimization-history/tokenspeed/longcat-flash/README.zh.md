# TokenSpeed LongCat-Flash 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `python/tokenspeed/runtime/models/longcat_flash.py` | [#1](https://github.com/lightseekorg/tokenspeed/pull/1), [#1582](https://github.com/lightseekorg/tokenspeed/pull/1582), [#1952](https://github.com/lightseekorg/tokenspeed/pull/1952), [#1973](https://github.com/lightseekorg/tokenspeed/pull/1973), [#4694](https://github.com/lightseekorg/tokenspeed/pull/4694) |
| `test/runtime/models/test_longcat_flash.py` | [#1582](https://github.com/lightseekorg/tokenspeed/pull/1582), [#1952](https://github.com/lightseekorg/tokenspeed/pull/1952), [#1973](https://github.com/lightseekorg/tokenspeed/pull/1973), [#4694](https://github.com/lightseekorg/tokenspeed/pull/4694) |
| `tokenspeed-kernel/test/ops/test_longcat_lsa_topk.py` | 未匹配到收录的 PR |

## PR 覆盖总览

- Git 时间线核对至 [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc)（2026-12-26）
- git 追溯 PR 数: 5
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 5
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-05-06 | [#1](https://github.com/lightseekorg/tokenspeed/pull/1) | merged | Use CUDA routing gemm for LongCat | `python/tokenspeed/runtime/models/longcat_flash.py` |
| 2026-09-19 | [#1582](https://github.com/lightseekorg/tokenspeed/pull/1582) | merged | fix(longcat): select precomputed SwiGLU expert routing | `test/runtime/models/test_longcat_flash.py`, `python/tokenspeed/runtime/models/longcat_flash.py` |
| 2026-10-04 | [#1952](https://github.com/lightseekorg/tokenspeed/pull/1952) | merged | fix(longcat): keep the attention branches in the dense row layout under attention DP | `test/runtime/models/test_longcat_flash.py`, `python/tokenspeed/runtime/models/longcat_flash.py` |
| 2026-10-04 | [#1973](https://github.com/lightseekorg/tokenspeed/pull/1973) | merged | fix(longcat): count the identity zero-expert residual once under MoE TP/EP | `test/runtime/models/test_longcat_flash.py`, `python/tokenspeed/runtime/models/longcat_flash.py` |
| 2026-12-15 | [#4694](https://github.com/lightseekorg/tokenspeed/pull/4694) | merged | refactor(longcat): run the LongCat backbone on the base loop | `python/tokenspeed/runtime/models/longcat_flash.py`, `test/runtime/models/test_longcat_flash.py` |

## 逐 PR diff 审计卡

### PR #1 - Use CUDA routing gemm for LongCat

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1
- 状态/时间: merged / 2026-05-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/longcat_flash.py`；关联提交 `e89cd8a04672`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 25 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/longcat_flash.py` modified +2/-2 (4 lines); hunks: -21,15 +21,14; -82,6 +81,7。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/longcat_flash.py` modified +2/-2 (4 lines); hunks: -21,15 +21,14; -82,6 +81,7
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/longcat_flash.py
@@ -21,15 +21,14 @@
-from typing import Any as _Any
-from tokenspeed_kernel.ops.routing.trtllm import dsv3_router_gemm as _dsv3_router_gemm
+from tokenspeed_kernel.ops.routing.cuda import dsv3_router_gemm as _dsv3_router_gemm
@@ -82,6 +81,7 @@
+from tokenspeed.runtime.utils.env import global_server_args_dict
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/longcat_flash.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/longcat_flash.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1582 - fix(longcat): select precomputed SwiGLU expert routing

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1582
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/longcat_flash.py`, `test/runtime/models/test_longcat_flash.py`；关联提交 `d1b101b39dd4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+86/-1，可读 patch 115 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_longcat_flash.py` modified +77/-1 (78 lines); hunks: -6,7 +6,7; -139,6 +139,82 @@ def test_identity_zero_expert_masks_and_adds_hidden_state(s...; symbols: test_identity_zero_expert_masks_and_adds_hidden_state, TestLongcatMoePlan, test_blackwell_ep4_plans_accept_zero_expert_routing, TestLongcatCheckpointLoading，涉及 `test_identity_zero_expert_masks_and_adds_hidden_state, TestLongcatMoePlan, test_blackwell_ep4_plans_accept_zero_expert_routing`；`python/tokenspeed/runtime/models/longcat_flash.py` modified +3/-0 (3 lines); hunks: -245,6 +245,9 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `test/runtime/models/test_longcat_flash.py` modified +77/-1 (78 lines); hunks: -6,7 +6,7; -139,6 +139,82 @@ def test_identity_zero_expert_masks_and_adds_hidden_state(s...; symbols: test_identity_zero_expert_masks_and_adds_hidden_state, TestLongcatMoePlan, test_blackwell_ep4_plans_accept_zero_expert_routing, TestLongcatCheckpointLoading
  - `python/tokenspeed/runtime/models/longcat_flash.py` modified +3/-0 (3 lines); hunks: -245,6 +245,9 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_longcat_flash.py
@@ -6,7 +6,7 @@
-from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
+from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput, TopKOutputFormat
@@ -139,6 +139,82 @@ def test_identity_zero_expert_masks_and_adds_hidden_state(self):
+class TestLongcatMoePlan(unittest.TestCase):
+    def test_blackwell_ep4_plans_accept_zero_expert_routing(self):
+        from tokenspeed_kernel.platform import current_platform
diff -- python/tokenspeed/runtime/models/longcat_flash.py
@@ -245,6 +245,9 @@ def __init__(
+            # LongCat applies its own zero-expert routing to gated SiLU experts.
+            activation="swiglu",
+            routing_mode="precomputed_topk",
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_longcat_flash.py` modified +77/-1
  - runtime: `python/tokenspeed/runtime/models/longcat_flash.py` modified +3/-0
- 验证与风险: diff 自带测试面 `test/runtime/models/test_longcat_flash.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1952 - fix(longcat): keep the attention branches in the dense row layout under attention DP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1952
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/longcat_flash.py`, `test/runtime/models/test_longcat_flash.py`；关联提交 `179b482fc279`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+472/-13，可读 patch 610 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_longcat_flash.py` modified +287/-0 (287 lines); hunks: -215,6 +215,293 @@ def test_blackwell_ep4_plans_accept_zero_expert_routing(se...; symbols: test_blackwell_ep4_plans_accept_zero_expert_routing, _fake_comm_ops, all_reduce, token_all_gather，涉及 `test_blackwell_ep4_plans_accept_zero_expert_routing, _fake_comm_ops, all_reduce`；`python/tokenspeed/runtime/models/longcat_flash.py` modified +92/-7 (99 lines); hunks: -362,6 +362,18 @@ def forward(; -448,13 +460,21 @@ def __init__(; symbols: forward, _RuntimeLongcatDecoderLayer, __init__, _init_comm，涉及 `forward, _RuntimeLongcatDecoderLayer, __init__`。
- 代码 diff 细节:
  - `test/runtime/models/test_longcat_flash.py` modified +287/-0 (287 lines); hunks: -215,6 +215,293 @@ def test_blackwell_ep4_plans_accept_zero_expert_routing(se...; symbols: test_blackwell_ep4_plans_accept_zero_expert_routing, _fake_comm_ops, all_reduce, token_all_gather
  - `python/tokenspeed/runtime/models/longcat_flash.py` modified +92/-7 (99 lines); hunks: -362,6 +362,18 @@ def forward(; -448,13 +460,21 @@ def __init__(; symbols: forward, _RuntimeLongcatDecoderLayer, __init__, _init_comm
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_longcat_flash.py
@@ -215,6 +215,293 @@ def test_blackwell_ep4_plans_accept_zero_expert_routing(self):
+def _fake_comm_ops(rank: int, gathers: list | None = None) -> dict:
+    """Single-process stand-ins for the comm ops, keyed by this rank's slot.
+    ``gathers`` records the group of every all-gather when given.
+    """
+    def all_reduce(tensor, group, **_):
+        return tensor
diff -- python/tokenspeed/runtime/models/longcat_flash.py
@@ -362,6 +362,18 @@ def forward(
+    """One LongCat layer: two attention/dense-MLP branches beside one MoE.
+    Row layout: the residual stream runs through the dense branches
+    (attention 0 -> MLP 0 -> attention 1 -> MLP 1), so the layer's rows follow
+    the dense comm pattern -- all-reduce (every attention-TP rank holds every
+    row of its attention DP group) or RSAG (each rank holds its scattered
+    share). The MoE is a side branch fed from attention 0's output; its own
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_longcat_flash.py` modified +287/-0
  - runtime: `python/tokenspeed/runtime/models/longcat_flash.py` modified +92/-7
- 验证与风险: diff 自带测试面 `test/runtime/models/test_longcat_flash.py`, `test/runtime/test_batch_log.py`, `test/runtime/test_hyperconnection_kernel_boundary.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1973 - fix(longcat): count the identity zero-expert residual once under MoE TP/EP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1973
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/longcat_flash.py`, `test/runtime/models/test_longcat_flash.py`；关联提交 `33c646730ea8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+110/-18，可读 patch 206 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_longcat_flash.py` modified +76/-13 (89 lines); hunks: -103,21 +103,31 @@ def test_moe_layer_rejects_partially_ignored_experts(self):; -138,8 +148,64 @@ def test_identity_zero_expert_masks_and_adds_hidden_state(s...; symbols: test_moe_layer_rejects_partially_ignored_experts, _zero_expert_moe, _zero_expert_topk, TestLongcatZeroExpert，涉及 `test_moe_layer_rejects_partially_ignored_experts, _zero_expert_moe, _zero_expert_topk`；`python/tokenspeed/runtime/models/longcat_flash.py` modified +34/-5 (39 lines); hunks: -52,6 +52,9; -219,13 +222,30 @@ def __init__(; symbols: __init__, get_moe_routed_weights, _apply_zero_experts，涉及 `__init__, get_moe_routed_weights, _apply_zero_experts`。
- 代码 diff 细节:
  - `test/runtime/models/test_longcat_flash.py` modified +76/-13 (89 lines); hunks: -103,21 +103,31 @@ def test_moe_layer_rejects_partially_ignored_experts(self):; -138,8 +148,64 @@ def test_identity_zero_expert_masks_and_adds_hidden_state(s...; symbols: test_moe_layer_rejects_partially_ignored_experts, _zero_expert_moe, _zero_expert_topk, TestLongcatZeroExpert
  - `python/tokenspeed/runtime/models/longcat_flash.py` modified +34/-5 (39 lines); hunks: -52,6 +52,9; -219,13 +222,30 @@ def __init__(; symbols: __init__, get_moe_routed_weights, _apply_zero_experts
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_longcat_flash.py
@@ -103,21 +103,31 @@ def test_moe_layer_rejects_partially_ignored_experts(self):
+def _zero_expert_moe(*, adds_residual: bool) -> _RuntimeLongcatMoE:
+    moe = object.__new__(_RuntimeLongcatMoE)
+    moe.zero_expert_num = 1
+    moe.n_routed_experts = 3
+    moe.zero_expert_type = "identity"
+    moe.adds_zero_expert_residual = adds_residual
diff -- python/tokenspeed/runtime/models/longcat_flash.py
@@ -52,6 +52,9 @@
+from tokenspeed.runtime.layers.moe.utils import (
+    get_all2all_backend as _get_all2all_backend,
+)
@@ -219,13 +222,30 @@ def __init__(
+        # The routed output leaves this module as one partial per MoE TP-EP
+        # rank and post_moe_comm sums the group (all-reduce or reduce-scatter),
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_longcat_flash.py` modified +76/-13
  - runtime: `python/tokenspeed/runtime/models/longcat_flash.py` modified +34/-5
- 验证与风险: diff 自带测试面 `test/runtime/models/test_longcat_flash.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4694 - refactor(longcat): run the LongCat backbone on the base loop

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4694
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/longcat_flash.py`, `test/runtime/models/test_longcat_flash.py`；关联提交 `6674471e61a4`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+132/-118，可读补丁 356 行。

- `python/tokenspeed/runtime/models/longcat_flash.py` modified +29/-91 (120 lines); hunks: -66,19 +66,14; -98,7 +93,12; symbols: _init_comm, forward, _RuntimeLongcatModel, __init__
- `test/runtime/models/test_longcat_flash.py` modified +98/-7 (105 lines); hunks: -555,11 +555,8 @@ def moe(hidden, num_global_tokens, max_num_tokens_per_gpu):; -576,19 +573,113 @@ def _run(self, *, mapping, local_tokens: int):; symbols: moe, _run, _inputs

```diff
diff -- python/tokenspeed/runtime/models/longcat_flash.py
@@ -66,19 +66,14 @@
-from tokenspeed.runtime.layers.vocab_parallel_embedding import (
-    VocabParallelEmbedding as _VocabParallelEmbedding,
-)
+from tokenspeed.runtime.models.base import BaseTransformerModel as _BaseTransformerModel
-from tokenspeed.runtime.models.base.transformer_model import (
-    notify_target_capture as _notify_target_capture,
diff -- test/runtime/models/test_longcat_flash.py
@@ -555,11 +555,8 @@ def moe(hidden, num_global_tokens, max_num_tokens_per_gpu):
-    def _run(self, *, mapping, local_tokens: int):
-        from tokenspeed.runtime.distributed import comm_manager as comm_module
-        rows_seen: dict = {}
-        layer = self._layer(mapping, rows_seen)
+    def _inputs(self, mapping, layer, local_tokens: int):
+        """The forward context, and the layer input in the previous layer's layout."""
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
