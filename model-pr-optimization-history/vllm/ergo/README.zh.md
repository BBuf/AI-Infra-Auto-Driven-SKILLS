# vLLM Amazon Ergo 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `recipes/models/Amazon-FMR/Ergo.yaml` | [#71113](https://github.com/vllm-project/vllm/pull/71113), [#71118](https://github.com/vllm-project/vllm/pull/71118), [#71232](https://github.com/vllm-project/vllm/pull/71232) |
| `vllm/models/ergo/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/configs.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/attention.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/model.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/moe.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/norm.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/moe.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/norm.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/strict_thinking.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/parser/ergo.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/reasoning/ergo_engine_reasoning_parser.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/renderers/ergo.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/tokenizers/ergo.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/tool_parsers/ergo_engine_tool_parser.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |

## PR 覆盖总览

- Git 时间线核对至 [b57e6c4dfb6b](https://github.com/vllm-project/vllm/commit/b57e6c4dfb6b6ecdb7358efb406ebf55f64bd2e9)（2026-12-08）
- git 追溯 PR 数: 4
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 4
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-01 | [#71113](https://github.com/vllm-project/vllm/pull/71113) | merged | [Recipe] Add Ergo | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-01 | [#71118](https://github.com/vllm-project/vllm/pull/71118) | merged | [Recipe] Ergo: use the official vllm/vllm-openai:amazon-fmr-ergo image | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-04 | [#71117](https://github.com/vllm-project/vllm/pull/71117) | merged | [Model] Add Ergo support | `vllm/models/ergo/nvidia/moe.py`, `vllm/tokenizers/ergo.py`, `vllm/models/ergo/nvidia/model.py` |
| 2026-12-08 | [#71232](https://github.com/vllm-project/vllm/pull/71232) | merged | [Recipe][ROCm] Add Amazon-FMR/Ergo on AMD Instinct MI350X and MI355X | `recipes/models/Amazon-FMR/Ergo.yaml` |

## 逐 PR diff 审计卡

### PR #71113 - [Recipe] Add Ergo

- 链接: https://github.com/vllm-project/vllm/pull/71113
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Amazon-FMR/Ergo.yaml`；关联提交 `42e38d2eea6c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+391/-0，可读 patch 392 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/Amazon-FMR/Ergo.yaml` added +391/-0 (391 lines); hunks: -0,0 +1,391。
- 代码 diff 细节:
  - `recipes/models/Amazon-FMR/Ergo.yaml` added +391/-0 (391 lines); hunks: -0,0 +1,391
- 关键代码摘录:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -0,0 +1,391 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "Ergo"
+  slug: "ergo"
+  provider: "Amazon FMR"
+  description: "1.1T-parameter MoE (55B active): 256 non-gated ReLU² experts (top-8) + one shared expert with per-expert output RMSNorm, GQA attention with sliding window on 3 of
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` added +391/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/Amazon-FMR/Ergo.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #71118 - [Recipe] Ergo: use the official vllm/vllm-openai:amazon-fmr-ergo image

- 链接: https://github.com/vllm-project/vllm/pull/71118
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Amazon-FMR/Ergo.yaml`；关联提交 `d98eaeac8a03`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+3/-4，可读 patch 23 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/Amazon-FMR/Ergo.yaml` modified +3/-4 (7 lines); hunks: -22,11 +22,10 @@ model:; -366,7 +365,7 @@ presets:。
- 代码 diff 细节:
  - `recipes/models/Amazon-FMR/Ergo.yaml` modified +3/-4 (7 lines); hunks: -22,11 +22,10 @@ model:; -366,7 +365,7 @@ presets:
- 关键代码摘录:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -22,11 +22,10 @@ model:
-  # TODO(public image): replace with the public tag once published.
-  docker_image: "inferactinc/dev:aag-ergo1-day0-x86_64-cu13-7fd7b0f"
+  docker_image: "vllm/vllm-openai:amazon-fmr-ergo"
-      note: "Serve from the Ergo day-0 image; no pip wheel is available yet."
+      note: "Serve from the dedicated Ergo image; no pip wheel is available yet."
@@ -366,7 +365,7 @@ presets:
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` modified +3/-4
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/Amazon-FMR/Ergo.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #71117 - [Model] Add Ergo support

- 链接: https://github.com/vllm-project/vllm/pull/71117
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/ergo/__init__.py`, `vllm/models/ergo/configs.py`, `vllm/models/ergo/nvidia/__init__.py`, `vllm/models/ergo/nvidia/attention.py`, `vllm/models/ergo/nvidia/model.py` 等 16 个文件；关联提交 `d6ee23fd2e8e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 77 个文件，+6840/-279，可读 patch 8220 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/ergo/nvidia/moe.py` added +312/-0 (312 lines); hunks: -0,0 +1,312; symbols: non_expert_linear_quant_config, ErgoMLP, __init__, forward，涉及 `non_expert_linear_quant_config, ErgoMLP, __init__`；`vllm/tokenizers/ergo.py` added +265/-0 (265 lines); hunks: -0,0 +1,265; symbols: ErgoTokenizer, from_pretrained, __init__, _is_control_piece，涉及 `ErgoTokenizer, from_pretrained, __init__`；`vllm/models/ergo/nvidia/model.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: ErgoDecoderLayer, __init__, forward, ErgoModel，涉及 `ErgoDecoderLayer, __init__, forward`；`vllm/models/ergo/strict_thinking.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: _scan_block_end_kernel, scan_block_end, mask_strict_thinking, ErgoStrictThinkingLogitsProcessor，涉及 `_scan_block_end_kernel, scan_block_end, mask_strict_thinking`。
- 代码 diff 细节:
  - `vllm/models/ergo/nvidia/moe.py` added +312/-0 (312 lines); hunks: -0,0 +1,312; symbols: non_expert_linear_quant_config, ErgoMLP, __init__, forward
  - `vllm/tokenizers/ergo.py` added +265/-0 (265 lines); hunks: -0,0 +1,265; symbols: ErgoTokenizer, from_pretrained, __init__, _is_control_piece
  - `vllm/models/ergo/nvidia/model.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: ErgoDecoderLayer, __init__, forward, ErgoModel
  - `vllm/models/ergo/strict_thinking.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: _scan_block_end_kernel, scan_block_end, mask_strict_thinking, ErgoStrictThinkingLogitsProcessor
  - `vllm/models/ergo/nvidia/ops/norm.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: _residual_norm_kernel, _residual_norm_impl, _residual_norm_fake, residual_norm
- 关键代码摘录:

```diff
diff -- vllm/models/ergo/nvidia/moe.py
@@ -0,0 +1,312 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
+output RMSNorm before the top-k sum, plus a shared expert."""
+from collections.abc import Iterable
+import torch
diff -- vllm/tokenizers/ergo.py
@@ -0,0 +1,265 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SentencePiece tokenizer of Ergo models.
+Ergo frames chat turns with SentencePiece CONTROL pieces, which text never
+encodes to. Decoding keeps them as their piece text unless special tokens are
+skipped, so the output parser can find them.
diff -- vllm/models/ergo/nvidia/model.py
@@ -0,0 +1,255 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/ergo/nvidia/moe.py` added +312/-0; `vllm/tokenizers/ergo.py` added +265/-0; `vllm/models/ergo/nvidia/model.py` added +255/-0; `vllm/models/ergo/strict_thinking.py` added +186/-0; `vllm/models/ergo/nvidia/ops/norm.py` added +144/-0; `vllm/models/ergo/nvidia/attention.py` added +106/-0
  - tests: `tests/tokenizers_/test_ergo.py` added +89/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tokenizers_/test_ergo.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71232 - [Recipe][ROCm] Add Amazon-FMR/Ergo on AMD Instinct MI350X and MI355X

- 状态/时间: merged / 2026-12-08T00:55:35Z

Ergo 的 ROCm 配方加入 MXFP4、BF16 激活、TP8 的组合，并列出工具调用与 DSpark 配置。原文对 MI350X 标记已验证，对 MI355X 标记支持。复现前应核对专用镜像、跳过量化的 K/V 层以及草稿参数。

`mi355x: supported` · [改动源码: `recipes/models/Amazon-FMR/Ergo.yaml`](https://github.com/vllm-project/vllm/blob/716091df5f0e99dc6e7631964bc9af4ac2f91220/recipes/models/Amazon-FMR/Ergo.yaml) · [完整补丁 129 行，1 个文件，+74/−1](https://github.com/vllm-project/vllm/pull/71232/files)

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
