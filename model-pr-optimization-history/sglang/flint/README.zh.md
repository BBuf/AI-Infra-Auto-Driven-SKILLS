# SGLang Flint 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Recursive/Flint.mdx` | [#45625](https://github.com/sgl-project/sglang/pull/45625), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938) |
| `docs/src/snippets/configs/RecursiveSI/flint.jsx` | [#45625](https://github.com/sgl-project/sglang/pull/45625) |
| `python/sglang/cli/_commands/RecursiveSI--flint.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/srt/arg_groups/model_overrides/flint.py` | [#45624](https://github.com/sgl-project/sglang/pull/45624) |
| `python/sglang/srt/configs/flint.py` | [#45624](https://github.com/sgl-project/sglang/pull/45624) |
| `python/sglang/srt/models/flint.py` | [#45624](https://github.com/sgl-project/sglang/pull/45624), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#55842](https://github.com/sgl-project/sglang/pull/55842), [#55863](https://github.com/sgl-project/sglang/pull/55863) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 8
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 8
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-21 | [#45625](https://github.com/sgl-project/sglang/pull/45625) | merged | [Doc] cookbook: Add Recursive Flint cookbook | `docs/src/snippets/configs/RecursiveSI/flint.jsx`, `docs/cookbook/autoregressive/Recursive/Flint.mdx` |
| 2026-10-27 | [#45624](https://github.com/sgl-project/sglang/pull/45624) | merged | [Feat] model: Add Flint (RecursiveSI/flint) support | `python/sglang/srt/models/flint.py`, `python/sglang/srt/configs/flint.py`, `python/sglang/srt/arg_groups/model_overrides/flint.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/flint.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/RecursiveSI--flint.json` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/Recursive/Flint.mdx` |
| 2026-12-07 | [#55842](https://github.com/sgl-project/sglang/pull/55842) | merged | [Refactor] layers: Move shared helpers out of model modules to their owners | `python/sglang/srt/models/flint.py` |
| 2026-12-07 | [#55863](https://github.com/sgl-project/sglang/pull/55863) | merged | [Refactor] attention: Let RadixAttention apply RoPE and decide the fused KV store | `python/sglang/srt/models/flint.py` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/Recursive/Flint.mdx` |

## 逐 PR diff 审计卡

### PR #45625 - [Doc] cookbook: Add Recursive Flint cookbook

- 链接: https://github.com/sgl-project/sglang/pull/45625
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Recursive/Flint.mdx`, `docs/src/snippets/configs/RecursiveSI/flint.jsx`；关联提交 `75878f27c88c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+316/-0，可读 patch 332 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/RecursiveSI/flint.jsx` added +153/-0 (153 lines); hunks: -0,0 +1,153；`docs/cookbook/autoregressive/Recursive/Flint.mdx` added +151/-0 (151 lines); hunks: -0,0 +1,151。
- 代码 diff 细节:
  - `docs/src/snippets/configs/RecursiveSI/flint.jsx` added +153/-0 (153 lines); hunks: -0,0 +1,153
  - `docs/cookbook/autoregressive/Recursive/Flint.mdx` added +151/-0 (151 lines); hunks: -0,0 +1,151
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/RecursiveSI/flint.jsx
@@ -0,0 +1,153 @@
+export const config = {
+  modelName: "Flint",
+  supportedHardware: ["h200", "b200", "b300", "gb300", "dgx-spark"],
+  // A single hidden dim: the engine renders nothing when matchDims is empty.
+  matchDims: [
+    { id: "variant", title: "Model Variant", showWhen: () => false, options: [{ id: "default", label: "Default" }] },
diff -- docs/cookbook/autoregressive/Recursive/Flint.mdx
@@ -0,0 +1,151 @@
+---
+title: Flint
+description: "Deploy Recursive's Flint with SGLang — a 40B Mixture-of-Experts model for fast, local agentic coding with a 262K context window — on NVIDIA H200, B200, B300, GB300,
+tag: NEW
+---
+## Deployment
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/RecursiveSI/flint.jsx` added +153/-0; `docs/cookbook/autoregressive/Recursive/Flint.mdx` added +151/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/RecursiveSI/flint.jsx`, `docs/cookbook/autoregressive/Recursive/Flint.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45624 - [Feat] model: Add Flint (RecursiveSI/flint) support

- 链接: https://github.com/sgl-project/sglang/pull/45624
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/flint.py`, `python/sglang/srt/configs/flint.py`, `python/sglang/srt/models/flint.py`；关联提交 `41fb719cf259`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+547/-32，可读 patch 760 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/flint.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: FlintMLP, forward, FlintAttention, __init__，涉及 `FlintMLP, forward, FlintAttention`；`python/sglang/srt/configs/flint.py` added +118/-0 (118 lines); hunks: -0,0 +1,118; symbols: FlintConfig, __init__，涉及 `FlintConfig, __init__`；`python/sglang/srt/arg_groups/model_overrides/flint.py` added +61/-0 (61 lines); hunks: -0,0 +1,61; symbols: _flint_overrides, _default_attention_backend，涉及 `_flint_overrides, _default_attention_backend`。
- 代码 diff 细节:
  - `python/sglang/srt/models/flint.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: FlintMLP, forward, FlintAttention, __init__
  - `python/sglang/srt/configs/flint.py` added +118/-0 (118 lines); hunks: -0,0 +1,118; symbols: FlintConfig, __init__
  - `python/sglang/srt/arg_groups/model_overrides/flint.py` added +61/-0 (61 lines); hunks: -0,0 +1,61; symbols: _flint_overrides, _default_attention_backend
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/flint.py
@@ -0,0 +1,289 @@
+import os
+import sys
+from typing import Iterable, Optional, Tuple
+import torch
+from torch import nn
+from sglang.srt.configs.flint import SLIDING_ATTENTION, FlintConfig
diff -- python/sglang/srt/configs/flint.py
@@ -0,0 +1,118 @@
+from typing import List, Optional, Union
+from transformers import PretrainedConfig
+SLIDING_ATTENTION = "sliding_attention"
+class FlintConfig(PretrainedConfig):
+    model_type = "flint"
+    keys_to_ignore_at_inference = ["past_key_values"]
diff -- python/sglang/srt/arg_groups/model_overrides/flint.py
@@ -0,0 +1,61 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/flint.py` added +289/-0; `python/sglang/srt/configs/flint.py` added +118/-0; `python/sglang/srt/arg_groups/model_overrides/flint.py` added +61/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/flint.py`, `python/sglang/srt/configs/flint.py`, `python/sglang/srt/arg_groups/model_overrides/flint.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/flint.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/flint.py` modified +1/-1 (2 lines); hunks: -10,6 +10,7; -25,7 +26,6; symbols: FlintMLP，涉及 `FlintMLP`。
- 代码 diff 细节:
  - `python/sglang/srt/models/flint.py` modified +1/-1 (2 lines); hunks: -10,6 +10,7; -25,7 +26,6; symbols: FlintMLP
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/flint.py
@@ -10,6 +10,7 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
@@ -25,7 +26,6 @@
-from sglang.srt.utils import add_prefix, set_weight_attrs
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/flint.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/flint.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- 链接: https://github.com/sgl-project/sglang/pull/50106
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/cli/_commands/RecursiveSI--flint.json`；关联提交 `b1970bc473cf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 139 个文件，+1357/-137，可读 patch 1738 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/cli/_commands/RecursiveSI--flint.json` added +7/-0 (7 lines); hunks: -0,0 +1,7。
- 代码 diff 细节:
  - `python/sglang/cli/_commands/RecursiveSI--flint.json` added +7/-0 (7 lines); hunks: -0,0 +1,7
- 关键代码摘录:

```diff
diff -- python/sglang/cli/_commands/RecursiveSI--flint.json
@@ -0,0 +1,7 @@
+[
+  {"hw":"h200","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=h200&variant=default","command":"sglang
+  {"hw":"b200","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=b200&variant=default","command":"sglang
+  {"hw":"b300","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=b300&variant=default","command":"sglang
+  {"hw":"gb300","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=gb300&variant=default","command":"sgla
+  {"hw":"dgx-spark","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=dgx-spark&variant=default","comman
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/cli/_commands/RecursiveSI--flint.json` added +7/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/RecursiveSI--flint.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Recursive/Flint.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Recursive/Flint.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Recursive/Flint.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Recursive/Flint.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Recursive/Flint.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Recursive/Flint.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- 链接: https://github.com/sgl-project/sglang/pull/55842
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/flint.py`；关联提交 `a64280166190`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 57 个文件，+854/-1102，可读 patch 2985 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/flint.py` modified +2/-1 (3 lines); hunks: -6,8 +6,10; -24,7 +26,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/flint.py` modified +2/-1 (3 lines); hunks: -6,8 +6,10; -24,7 +26,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/flint.py
@@ -6,8 +6,10 @@
+from sglang.srt.layers.attention.fused_set_kv_buffer import enable_fused_set_kv_buffer
+from sglang.srt.layers.qk_norm import apply_qk_norm
@@ -24,7 +26,6 @@
-from sglang.srt.models.utils import apply_qk_norm, enable_fused_set_kv_buffer
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/flint.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/flint.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55863 - [Refactor] attention: Let RadixAttention apply RoPE and decide the fused KV store

- 状态/时间: merged / 2026-12-07T07:39:41Z

Flint 等调用方可把旋转位置编码和是否顺便写 K/V 的判断交由 RadixAttention。层接口保留独立的关闭项和输出类型，以适应不支持融合写入的缓存布局。应对比融合与独立写入的 K/V 以及后续 decode 输出。

`allow_fused_kv_store: bool = True,` · [改动源码: `python/sglang/srt/layers/radix_attention.py`](https://github.com/sgl-project/sglang/blob/9c0721f5391b96f5ae4849c8d71902eeac58f257/python/sglang/srt/layers/radix_attention.py) · [完整补丁 794 行，15 个文件，+164/−222](https://github.com/sgl-project/sglang/pull/55863/files)

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Recursive/Flint.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/Recursive/Flint.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: Flint

```diff
diff -- docs/cookbook/autoregressive/Recursive/Flint.mdx
@@ -3,8 +3,11 @@ title: Flint
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
