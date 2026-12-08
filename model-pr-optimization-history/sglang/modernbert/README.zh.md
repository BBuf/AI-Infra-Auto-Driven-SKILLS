# SGLang ModernBERT 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` | [#11256](https://github.com/sgl-project/sglang/pull/11256) |
| `python/sglang/srt/models/modernbert.py` | [#11256](https://github.com/sgl-project/sglang/pull/11256), [#55506](https://github.com/sgl-project/sglang/pull/55506) |

## PR 覆盖总览

- Git 时间线核对至 [1e14b05c1741](https://github.com/sgl-project/sglang/commit/1e14b05c174142c087e2c88ffc2545c8e673112c)（2026-12-08）
- git 追溯 PR 数: 2
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 2
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#11256](https://github.com/sgl-project/sglang/pull/11256) | merged | [Feat] model: Support ModernBERT embeddings | `python/sglang/srt/models/modernbert.py`, `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` |
| 2026-12-06 | [#55506](https://github.com/sgl-project/sglang/pull/55506) | merged | [Fix] models: Import add_prefix from its new module in ModernBERT | `python/sglang/srt/models/modernbert.py` |

## 逐 PR diff 审计卡

### PR #11256 - [Feat] model: Support ModernBERT embeddings

- 链接: https://github.com/sgl-project/sglang/pull/11256
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx`, `python/sglang/srt/models/modernbert.py`；关联提交 `7432aea11574`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+562/-1，可读 patch 606 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/modernbert.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: ModernBertEmbeddings, __init__, forward, ModernBertSelfAttention，涉及 `ModernBertEmbeddings, __init__, forward`；`docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` added +52/-0 (52 lines); hunks: -0,0 +1,52。
- 代码 diff 细节:
  - `python/sglang/srt/models/modernbert.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: ModernBertEmbeddings, __init__, forward, ModernBertSelfAttention
  - `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` added +52/-0 (52 lines); hunks: -0,0 +1,52
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/modernbert.py
@@ -0,0 +1,485 @@
+# Copyright 2023-2025 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx
@@ -0,0 +1,52 @@
+---
+title: ModernBERT-base
+description: Serve ModernBERT-base on one NVIDIA GPU and get a normalized vector for each input text.
+tag: NEW
+modalities: [text]
+---
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/modernbert.py` added +485/-0
  - docs: `docs/cookbook/autoregressive/AnswerAI/ModernBERT.mdx` added +52/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55506 - [Fix] models: Import add_prefix from its new module in ModernBERT

- 链接: https://github.com/sgl-project/sglang/pull/55506
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/modernbert.py`；关联提交 `4c2b1aed5335`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 13 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/modernbert.py` modified +1/-1 (2 lines); hunks: -33,11 +33,11; symbols: ModernBertEmbeddings，涉及 `ModernBertEmbeddings`。
- 代码 diff 细节:
  - `python/sglang/srt/models/modernbert.py` modified +1/-1 (2 lines); hunks: -33,11 +33,11; symbols: ModernBertEmbeddings
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/modernbert.py
@@ -33,11 +33,11 @@
+from sglang.srt.layers.utils.common import add_prefix
-from sglang.srt.utils import add_prefix
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/modernbert.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
