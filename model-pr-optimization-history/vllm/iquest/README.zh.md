# vLLM IQuest Q1/LoopCoder 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `vllm/model_executor/models/iquest_loopcoder.py` | [#31575](https://github.com/vllm-project/vllm/pull/31575), [#31916](https://github.com/vllm-project/vllm/pull/31916), [#32064](https://github.com/vllm-project/vllm/pull/32064), [#33063](https://github.com/vllm-project/vllm/pull/33063), [#43167](https://github.com/vllm-project/vllm/pull/43167), [#51665](https://github.com/vllm-project/vllm/pull/51665), [#52136](https://github.com/vllm-project/vllm/pull/52136), [#52147](https://github.com/vllm-project/vllm/pull/52147), [#54079](https://github.com/vllm-project/vllm/pull/54079), [#58550](https://github.com/vllm-project/vllm/pull/58550), [#64528](https://github.com/vllm-project/vllm/pull/64528), [#66834](https://github.com/vllm-project/vllm/pull/66834), ... (13 total) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 13
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 14
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-01-08 | [#31575](https://github.com/vllm-project/vllm/pull/31575) | merged | [Model] Support IQuestCoder model | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-01-09 | [#31916](https://github.com/vllm-project/vllm/pull/31916) | merged | [1/N][Attention] Restructure attention: move files | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-01-26 | [#33063](https://github.com/vllm-project/vllm/pull/33063) | merged | [Chore] Update type annotation of `input_ids` in model forward | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-01-27 | [#32064](https://github.com/vllm-project/vllm/pull/32064) | merged | [5/N][Attention] Finish eliminating `vllm/attention` folder | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-06-05 | [#43167](https://github.com/vllm-project/vllm/pull/43167) | merged | Remove KV cache scale boilerplate from model weight loading methods | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-08-13 | [#52147](https://github.com/vllm-project/vllm/pull/52147) | merged | Standardise weight tying on `ParallelLMHead.tie_weights` | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-08-20 | [#51665](https://github.com/vllm-project/vllm/pull/51665) | merged | Fix weight tying | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-08-28 | [#54079](https://github.com/vllm-project/vllm/pull/54079) | merged | [Mypy] Fix mypy typing for model interfaces and H/I models | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-09-16 | [#52136](https://github.com/vllm-project/vllm/pull/52136) | merged | [Docs] Add `pydocstyle` to the `ruff` rules | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-09-24 | [#58550](https://github.com/vllm-project/vllm/pull/58550) | merged | [Chore] Use Transformers v5 names and drop redundant processor `use_fast` | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-11-07 | [#64528](https://github.com/vllm-project/vllm/pull/64528) | merged | [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405 | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-11 | [#66834](https://github.com/vllm-project/vllm/pull/66834) | merged | [Chore] Remove the dual-chunk attention leftovers | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-11-24 | [#69703](https://github.com/vllm-project/vllm/pull/69703) | merged | [Model] Decouple Afmoe, Jamba and IQuestLoopCoder from llama.py | `vllm/model_executor/models/iquest_loopcoder.py` |

## 逐 PR diff 审计卡

### PR #31575 - [Model] Support IQuestCoder model

- 链接: https://github.com/vllm-project/vllm/pull/31575
- 状态/时间: merged / 2026-01-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `fe86be66c555`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+605/-0，可读 patch 627 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` added +595/-0 (595 lines); hunks: -0,0 +1,595; symbols: LoopCoderAttention, __init__, forward, LoopCoderDecoderLayer，涉及 `LoopCoderAttention, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` added +595/-0 (595 lines); hunks: -0,0 +1,595; symbols: LoopCoderAttention, __init__, forward, LoopCoderDecoderLayer
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -0,0 +1,595 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` added +595/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31916 - [1/N][Attention] Restructure attention: move files

- 链接: https://github.com/vllm-project/vllm/pull/31916
- 状态/时间: merged / 2026-01-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `2612ba9285d8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 195 个文件，+425/-395，可读 patch 3157 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -24,7 +24,6; -48,6 +47,7。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -24,7 +24,6; -48,6 +47,7
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -24,7 +24,6 @@
-from vllm.attention.backends.abstract import AttentionType
@@ -48,6 +47,7 @@
+from vllm.v1.attention.backend import AttentionType
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33063 - [Chore] Update type annotation of `input_ids` in model forward

- 链接: https://github.com/vllm-project/vllm/pull/33063
- 状态/时间: merged / 2026-01-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `dcd80206b7a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 164 个文件，+243/-241，可读 patch 2158 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -438,7 +438,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -570,7 +570,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward，涉及 `embed_input_ids, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -438,7 +438,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -570,7 +570,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -438,7 +438,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
@@ -570,7 +570,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32064 - [5/N][Attention] Finish eliminating `vllm/attention` folder

- 链接: https://github.com/vllm-project/vllm/pull/32064
- 状态/时间: merged / 2026-01-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `a608b4c6c2b9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 151 个文件，+585/-527，可读 patch 2850 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -24,10 +24,10。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -24,10 +24,10
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -24,10 +24,10 @@
-from vllm.attention.layer import Attention
+from vllm.model_executor.layers.attention import Attention
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43167 - Remove KV cache scale boilerplate from model weight loading methods

- 链接: https://github.com/vllm-project/vllm/pull/43167
- 状态/时间: merged / 2026-06-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `62215e72c6ff`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+88/-731，可读 patch 1251 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-12 (12 lines); hunks: -476,18 +476,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-12 (12 lines); hunks: -476,18 +476,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -476,18 +476,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-            if self.quant_config is not None and (
-                scale_name := self.quant_config.get_cache_scale(name)
-            ):
-                # Loading kv cache quantization scales
-                param = params_dict[scale_name]
-                weight_loader = getattr(param, "weight_loader", default_weight_loader)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52147 - Standardise weight tying on `ParallelLMHead.tie_weights`

- 链接: https://github.com/vllm-project/vllm/pull/52147
- 状态/时间: merged / 2026-08-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `80d6d557f307`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+191/-214，可读 patch 820 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +7/-8 (15 lines); hunks: -541,15 +541,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +7/-8 (15 lines); hunks: -541,15 +541,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -541,15 +541,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.lm_head = ParallelLMHead(
+            config.vocab_size,
+            config.hidden_size,
+            quant_config=quant_config,
+            prefix=maybe_prefix(prefix, "lm_head"),
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +7/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51665 - Fix weight tying

- 链接: https://github.com/vllm-project/vllm/pull/51665
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `f0c14b4f776b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 70 个文件，+526/-238，可读 patch 1287 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-4 (5 lines); hunks: -575,8 +575,5 @@ def compute_logits(; symbols: compute_logits, load_weights，涉及 `compute_logits, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-4 (5 lines); hunks: -575,8 +575,5 @@ def compute_logits(; symbols: compute_logits, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -575,8 +575,5 @@ def compute_logits(
-        loader = AutoWeightsLoader(
-            self,
-            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
-        )
+        loader = AutoWeightsLoader(self)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54079 - [Mypy] Fix mypy typing for model interfaces and H/I models

- 链接: https://github.com/vllm-project/vllm/pull/54079
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `21fa2c5a2a47`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+222/-137，可读 patch 983 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +10/-6 (16 lines); hunks: -16,7 +16,7; -487,11 +487,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +10/-6 (16 lines); hunks: -16,7 +16,7; -487,11 +487,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -16,7 +16,7 @@
-from collections.abc import Iterable
+from collections.abc import Callable, Iterable
@@ -487,11 +487,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                    name = maybe_remap_kv_scale_name(name, params_dict)
-                    if name is None:
+                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +10/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- 链接: https://github.com/vllm-project/vllm/pull/52136
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `8c1557a79c53`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2002 个文件，+15050/-14295，可读 patch 84301 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-0 (1 lines); hunks: -321,6 +321,7 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-0 (1 lines); hunks: -321,6 +321,7 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -321,6 +321,7 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #58550 - [Chore] Use Transformers v5 names and drop redundant processor `use_fast`

- 链接: https://github.com/vllm-project/vllm/pull/58550
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `d881812500b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 218 个文件，+869/-813，可读 patch 6698 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -22,7 +22,7; -60,7 +60,7; symbols: LoopCoderAttention, __init__, forward, LoopCoderDecoderLayer，涉及 `LoopCoderAttention, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -22,7 +22,7; -60,7 +60,7; symbols: LoopCoderAttention, __init__, forward, LoopCoderDecoderLayer
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -22,7 +22,7 @@
-from transformers import PretrainedConfig
+from transformers import PreTrainedConfig
@@ -60,7 +60,7 @@
-        config: PretrainedConfig,
+        config: PreTrainedConfig,
@@ -210,7 +210,7 @@ def forward(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #64528 - [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405

- 链接: https://github.com/vllm-project/vllm/pull/64528
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `690364833e80`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 286 个文件，+1345/-954，可读 patch 5976 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +4/-6 (10 lines); hunks: -386,12 +386,10 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +4/-6 (10 lines); hunks: -386,12 +386,10 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -386,12 +386,10 @@ def __init__(
-                "This model uses sliding window but `max_window_layers` = {} "
-                "is less than `num_hidden_layers` = {}. Please open an issue "
-                "to discuss this feature.".format(
-                    config.max_window_layers,
-                    config.num_hidden_layers,
-                )
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +4/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `1bd28e713bb9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+78/-100，可读 patch 268 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \；`docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm；`docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:；`requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \。
- 代码 diff 细节:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- 关键代码摘录:

```diff
diff -- docker/Dockerfile.efa
@@ -1,100 +1,33 @@
-# AWS EFA variant of a vllm-openai image. Adds the EFA userspace stack
-# (libfabric, aws-ofi-nccl, hwloc), the EFA Mooncake wheel (x86_64 only),
-# and DeepEP rebuilt from the amazon-contributing fork for NCCL GIN over EFA.
+# DeepEP for AWS EFA on top of a vllm-openai image: rebuilds DeepEP from the
+# amazon-contributing fork, whose deepep_v2 backend carries EP traffic over EFA
+# through NCCL GIN, and routes NCCL over aws-ofi-nccl. Published as *-efa.
diff -- docker/Dockerfile
@@ -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=
+# AWS EFA userspace (libfabric, aws-ofi-nccl), installed with the KV connectors.
+ARG EFA_INSTALLER_VERSION=1.51.0
+ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c
@@ -1210,6 +1213,8 @@ RUN mv vllm src/vllm
+ARG EFA_INSTALLER_VERSION
+ARG EFA_INSTALLER_SHA256
diff -- docs/contributing/dockerfile/dockerfile.md
@@ -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional source-built Triton
```

- 提取文件（未人工审阅）:
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66834 - [Chore] Remove the dual-chunk attention leftovers

- 链接: https://github.com/vllm-project/vllm/pull/66834
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `61efa50b1660`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+13/-479，可读 patch 1066 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-14 (14 lines); hunks: -18,7 +18,6; -69,7 +68,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-14 (14 lines); hunks: -18,7 +18,6; -69,7 +68,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -18,7 +18,6 @@
-from typing import Any
@@ -69,7 +68,6 @@ def __init__(
-        dual_chunk_attention_config: dict[str, Any] | None = None,
@@ -93,7 +91,6 @@ def __init__(
-        self.dual_chunk_attention_config = dual_chunk_attention_config
@@ -124,7 +121,6 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-14
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #69703 - [Model] Decouple Afmoe, Jamba and IQuestLoopCoder from llama.py

- 链接: https://github.com/vllm-project/vllm/pull/69703
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/iquest_loopcoder.py`；关联提交 `850fd21d7523`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+123/-4，可读 patch 217 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/iquest_loopcoder.py` modified +41/-2 (43 lines); hunks: -26,10 +26,13; -44,7 +47,6; symbols: IQuestLoopCoderMLP, __init__, forward, LoopCoderAttention，涉及 `IQuestLoopCoderMLP, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +41/-2 (43 lines); hunks: -26,10 +26,13; -44,7 +47,6; symbols: IQuestLoopCoderMLP, __init__, forward, LoopCoderAttention
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -26,10 +26,13 @@
+from vllm.model_executor.layers.activation import SiluAndMul
+from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
+    MergedColumnParallelLinear,
@@ -44,7 +47,6 @@
-from vllm.model_executor.models.llama import LlamaMLP
@@ -56,6 +58,43 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +41/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
