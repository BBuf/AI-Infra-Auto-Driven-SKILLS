# SGLang Hunyuan3 Preview 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` | [#36823](https://github.com/sgl-project/sglang/pull/36823), [#56350](https://github.com/sgl-project/sglang/pull/56350) |
| `docs/cookbook/autoregressive/Tencent/Hy3.mdx` | [#38691](https://github.com/sgl-project/sglang/pull/38691) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` | [#30223](https://github.com/sgl-project/sglang/pull/30223) |
| `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx` | [#38691](https://github.com/sgl-project/sglang/pull/38691) |
| `docs/src/snippets/configs/tencent/hy3-preview.jsx` | [#56350](https://github.com/sgl-project/sglang/pull/56350) |
| `docs/src/snippets/configs/tencent/hy3.jsx` | [#38691](https://github.com/sgl-project/sglang/pull/38691) |
| `python/sglang/cli/_commands/tencent--Hy3-FP8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/tencent--Hy3.json` | 未匹配到收录的 PR |
| `python/sglang/srt/function_call/hunyuan_detector.py` | [#23533](https://github.com/sgl-project/sglang/pull/23533) |
| `test/registered/unit/function_call/test_hunyuan_detector.py` | [#23533](https://github.com/sgl-project/sglang/pull/23533) |

## PR 覆盖总览

- Git 时间线核对至 [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2)（2026-12-12）
- git 追溯 PR 数: 5
- 原文档显式引用补充 PR 数: 2
- 当前文档总 PR 数: 7
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-04-23 | [#23532](https://github.com/sgl-project/sglang/pull/23532) | merged | docs: add Hunyuan 3 Preview cookbook | `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx`, `docs_new/docs.json` |
| 2026-04-24 | [#23533](https://github.com/sgl-project/sglang/pull/23533) | merged | support Hy3 preview | `test/registered/unit/function_call/test_hunyuan_detector.py`, `python/sglang/srt/function_call/hunyuan_detector.py` |
| 2026-07-06 | [#30201](https://github.com/sgl-project/sglang/pull/30201) | merged | cookbook: add Hunyuan 3 (Hy3) Day-0 page | `docs_new/src/snippets/configs/tencent/hy3.jsx`, `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx` |
| 2026-08-11 | [#30223](https://github.com/sgl-project/sglang/pull/30223) | merged | Add Hunyuan3 On Ascend Doc | `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` |
| 2026-08-28 | [#36823](https://github.com/sgl-project/sglang/pull/36823) | merged | [Docs] Rename Tencent cookbook page titles to "Hy4 preview" / "Hy3 preview" | `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` |
| 2026-12-07 | [#38691](https://github.com/sgl-project/sglang/pull/38691) | merged | [Doc] [NPU] hy3: Add Ascend A3 deployment to the cookbook | `docs/src/snippets/configs/tencent/hy3.jsx`, `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs/cookbook/autoregressive/Tencent/Hy3.mdx` |
| 2026-12-09 | [#56350](https://github.com/sgl-project/sglang/pull/56350) | merged | [Doc] [NPU] Cookbook: Add Ascend recipes for Hy3 Preview and Qwen3 BF16 | `docs/src/snippets/configs/tencent/hy3-preview.jsx`, `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` |

## 逐 PR diff 审计卡

### PR #23532 - docs: add Hunyuan 3 Preview cookbook

- 链接: https://github.com/sgl-project/sglang/pull/23532
- 状态/时间: merged / 2026-04-23
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+707/-0，可读 patch 716 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs: add Hunyuan 3 Preview cookbook」；模型线: Hunyuan3 Preview；类别: 文档/测试/CI；主要 diff: `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx`, `docs_new/docs.json`；技术摘要: 覆盖「docs: add Hunyuan 3 Preview cookbook」；主要实现面是 `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx`, `docs_new/docs.json`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` added +527/-0 (527 lines); hunks: -0,0 +1,527; symbols: GPUs，涉及 `GPUs`；`docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` added +174/-0 (174 lines); hunks: -0,0 +1,174; symbols: GPUs，涉及 `GPUs`；`docs_new/docs.json` modified +6/-0 (6 lines); hunks: -1067,6 +1067,12。
- 代码 diff 细节:
  - `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` added +527/-0 (527 lines); hunks: -0,0 +1,527; symbols: GPUs
  - `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` added +174/-0 (174 lines); hunks: -0,0 +1,174; symbols: GPUs
  - `docs_new/docs.json` modified +6/-0 (6 lines); hunks: -1067,6 +1067,12
- 关键代码摘录:

```diff
diff -- docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx
@@ -0,0 +1,527 @@
+---
+title: Hunyuan 3 Preview
+metatags:
+    description: "Deploy Tencent Hunyuan 3 Preview BF16 (~276B / ~20B active MoE) on NVIDIA GPUs with SGLang — hybrid thinking, native tool calling, 256K context, and built-in MTP
+tag: NEW
+---
diff -- docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx
@@ -0,0 +1,174 @@
+export const Hunyuan3PreviewDeployment = () => {
+  // Hunyuan 3 Preview (~276B total / ~20B active MoE) — BF16 only.
+  // ~552GB weights; 80GB-class GPUs (A100/H100) cannot fit single-node.
+  //   H200 (141GB): tp=8
+  //   B200 (180GB): tp=8
+  //   B300 (275GB): tp=4
diff -- docs_new/docs.json
@@ -1067,6 +1067,12 @@
```

- 已读文件:
  - docs: `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` added +527/-0; `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` added +174/-0; `docs_new/docs.json` modified +6/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/docs.json`, `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #23533 - support Hy3 preview

- 链接: https://github.com/sgl-project/sglang/pull/23533
- 状态/时间: merged / 2026-04-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/hunyuan_detector.py`, `test/registered/unit/function_call/test_hunyuan_detector.py`；关联提交 `6d038614760f`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 25 个文件，+4095/-3，可读 patch 4205 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「support Hy3 preview」；模型线: Hunyuan3 Preview；类别: 文档/测试/CI；主要 diff: `test/registered/unit/function_call/test_hunyuan_detector.py`, `python/sglang/srt/function_call/hunyuan_detector.py`；技术摘要: 覆盖「support Hy3 preview」；主要实现面是 `test/registered/unit/function_call/test_hunyuan_detector.py`, `python/sglang/srt/function_call/hunyuan_detector.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/unit/function_call/test_hunyuan_detector.py` added +733/-0 (733 lines); hunks: -0,0 +1,733; symbols: _make_tools, TestHunyuanDetectorHasToolCall, setUp, test_has_tool_call_true，涉及 `_make_tools, TestHunyuanDetectorHasToolCall, setUp`；`python/sglang/srt/function_call/hunyuan_detector.py` added +476/-0 (476 lines); hunks: -0,0 +1,476; symbols: HunyuanDetector, __init__, _normalize_type, _get_arg_schema，涉及 `HunyuanDetector, __init__, _normalize_type`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_hunyuan_detector.py` added +733/-0 (733 lines); hunks: -0,0 +1,733; symbols: _make_tools, TestHunyuanDetectorHasToolCall, setUp, test_has_tool_call_true
  - `python/sglang/srt/function_call/hunyuan_detector.py` added +476/-0 (476 lines); hunks: -0,0 +1,476; symbols: HunyuanDetector, __init__, _normalize_type, _get_arg_schema
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_hunyuan_detector.py
@@ -0,0 +1,733 @@
+"""Unit tests for HunyuanDetector - no server, no model loading."""
+import json
+import unittest
+from sglang.srt.entrypoints.openai.protocol import Function, Tool
+from sglang.srt.function_call.hunyuan_detector import HunyuanDetector
+from sglang.test.ci.ci_register import register_cpu_ci
diff -- python/sglang/srt/function_call/hunyuan_detector.py
@@ -0,0 +1,476 @@
+import json
+import logging
+import re
+from typing import Any, Dict, List, Optional, Set
+from sglang.srt.entrypoints.openai.protocol import Tool
+from sglang.srt.environ import envs
```

- 已读文件:
  - tests: `test/registered/unit/function_call/test_hunyuan_detector.py` added +733/-0
  - runtime: `python/sglang/srt/function_call/hunyuan_detector.py` added +476/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/entrypoints/openai/test_serving_chat.py`, `test/registered/unit/function_call/test_hunyuan_detector.py`, `test/registered/unit/parser/test_reasoning_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #30201 - cookbook: add Hunyuan 3 (Hy3) Day-0 page

- 链接: https://github.com/sgl-project/sglang/pull/30201
- 状态/时间: merged / 2026-07-06
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+944/-2，可读 patch 970 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「cookbook: add Hunyuan 3 (Hy3) Day-0 page」；模型线: Hunyuan3 Preview；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/tencent/hy3.jsx`, `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx`；技术摘要: 覆盖「cookbook: add Hunyuan 3 (Hy3) Day-0 page」；主要实现面是 `docs_new/src/snippets/configs/tencent/hy3.jsx`, `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/tencent/hy3.jsx` added +546/-0 (546 lines); hunks: -0,0 +1,546；`docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx` added +26/-0 (26 lines); hunks: -0,0 +1,26；`docs_new/cookbook/autoregressive/Tencent/Hy3.mdx` added +370/-0 (370 lines); hunks: -0,0 +1,370；`docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -136,7 +136,7 @@ metatags:。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/tencent/hy3.jsx` added +546/-0 (546 lines); hunks: -0,0 +1,546
  - `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx` added +26/-0 (26 lines); hunks: -0,0 +1,26
  - `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx` added +370/-0 (370 lines); hunks: -0,0 +1,370
  - `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -136,7 +136,7 @@ metatags:
  - `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/tencent/hy3.jsx
@@ -0,0 +1,546 @@
+// Hy3 cookbook config. Consumed by _deployment.jsx + _playground.jsx;
+// see _deployment.jsx header for the field contract.
+//
+// The shipping Hy3 tokenizer appends a shared suffix to every special token
+// (e.g. <tool_calls:TAG>); SGLang's `hunyuan` reasoning/tool-call parsers
+// resolve the real token strings from the vocab at runtime (PR #29920), so the
diff -- docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx
@@ -0,0 +1,26 @@
+// Hy3 per-cell benchmark numbers, keyed by the same `match` tuple as hy3.jsx cells.
+// See _deployment.jsx for the speed/accuracy schema.
+// H200 BF16 low-latency + balanced verified on 8×H200 (sgl-eval, single-shot, temp=0).
+// FP8 cells not yet verified.
+export const benchmarks = [
+  { match: { hw: "h200",  variant: "default", quant: "bf16", strategy: "low-latency",     nodes: "single" }, gsm8k_pct: 95.75 },
diff -- docs_new/cookbook/autoregressive/Tencent/Hy3.mdx
@@ -0,0 +1,370 @@
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/tencent/hy3.jsx` added +546/-0; `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx` added +26/-0; `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx` added +370/-0; `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1; `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +0/-1; `docs_new/docs.json` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx`, `docs_new/cookbook/autoregressive/intro.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #30223 - Add Hunyuan3 On Ascend Doc

- 链接: https://github.com/sgl-project/sglang/pull/30223
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx`；关联提交 `f148eb6e6ea5`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+389/-0，可读 patch 397 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add Hunyuan3 On Ascend Doc」；模型线: Hunyuan3 Preview；类别: 文档/测试/CI；主要 diff: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx`；技术摘要: 覆盖「Add Hunyuan3 On Ascend Doc」；主要实现面是 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` added +388/-0 (388 lines); hunks: -0,0 +1,388。
- 代码 diff 细节:
  - `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` added +388/-0 (388 lines); hunks: -0,0 +1,388
- 关键代码摘录:

```diff
diff -- docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx
@@ -0,0 +1,388 @@
+---
+title: "Hy3"
+metatags:
+  description: "Deploy Hy3 model with SGLang on Ascend NPUs, including single-node deployment and speculative decoding."
+---
+## Introduction
```

- 已读文件:
  - docs: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` added +388/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/docs.json`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36823 - [Docs] Rename Tencent cookbook page titles to "Hy4 preview" / "Hy3 preview"

- 链接: https://github.com/sgl-project/sglang/pull/36823
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`；关联提交 `989e51ba9c4c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+12/-12，可读 patch 87 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +3/-3 (6 lines); hunks: -1,12 +1,12。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +3/-3 (6 lines); hunks: -1,12 +1,12
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx
@@ -1,12 +1,12 @@
-title: Hunyuan 3 Preview
+title: Hy3 preview
-    description: "Deploy Tencent Hunyuan 3 Preview BF16 (~276B / ~20B active MoE) on NVIDIA GPUs with SGLang — hybrid thinking, native tool calling, 256K context, and built-in MTP
+    description: "Deploy Tencent Hy3 preview BF16 (~276B / ~20B active MoE) on NVIDIA GPUs with SGLang — hybrid thinking, native tool calling, 256K context, and built-in MTP specu
-Hunyuan 3 Preview (Hy3-preview) is Tencent's preview of its third-generation flagship MoE language model, featuring hybrid thinking, native tool calling, long-context reasoning, a
+Hy3 preview is Tencent's preview of its third-generation flagship MoE language model, featuring hybrid thinking, native tool calling, long-context reasoning, and Multi-Token Predi
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +3/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38691 - [Doc] [NPU] hy3: Add Ascend A3 deployment to the cookbook

- 链接: https://github.com/sgl-project/sglang/pull/38691
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Tencent/Hy3.mdx`, `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs/src/snippets/configs/tencent/hy3.jsx`；关联提交 `673b454fc1d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+289/-26，可读 patch 490 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/tencent/hy3.jsx` modified +72/-14 (86 lines); hunks: -13,7 +13,7; -37,6 +37,7 @@ export const config = {；`docs/src/snippets/configs/tencent/hy3-benchmarks.jsx` modified +1/-0 (1 lines); hunks: -3,6 +3,7；`docs/cookbook/autoregressive/Tencent/Hy3.mdx` modified +216/-12 (228 lines); hunks: -10,11 +10,11 @@ modalities: [text]; -32,21 +32,64 @@ Run the **Python** output of the command panel below in that...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/tencent/hy3.jsx` modified +72/-14 (86 lines); hunks: -13,7 +13,7; -37,6 +37,7 @@ export const config = {
  - `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx` modified +1/-0 (1 lines); hunks: -3,6 +3,7
  - `docs/cookbook/autoregressive/Tencent/Hy3.mdx` modified +216/-12 (228 lines); hunks: -10,11 +10,11 @@ modalities: [text]; -32,21 +32,64 @@ Run the **Python** output of the command panel below in that...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/tencent/hy3.jsx
@@ -13,7 +13,7 @@
-  supportedHardware: ["h200", "b200", "b300", "gb200", "gb300"],
+  supportedHardware: ["h200", "b200", "b300", "gb200", "gb300", "a3"],
@@ -37,6 +37,7 @@ export const config = {
+    MODEL_PATH: { target: "command", label: "Local Hy3 directory (Ascend)", default: "/path/to/Hy3", showWhen: (sel) => sel.hw === "a3" },
@@ -46,7 +47,11 @@ export const config = {
-  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
diff -- docs/src/snippets/configs/tencent/hy3-benchmarks.jsx
@@ -3,6 +3,7 @@
+  { match: { hw: "a3",    variant: "default", quant: "bf16", strategy: "balanced",        nodes: "single" }, sglang_version: "c5bd3d7dce", accuracy: { gsm8k_1shot_pct: 96.59 }, no
diff -- docs/cookbook/autoregressive/Tencent/Hy3.mdx
@@ -10,11 +10,11 @@ modalities: [text]
-For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The two paths below match the **Python / Docker** toggle i
+For all methods and hardware platforms, see the [official SGLang installation guide](/docs/get-started/install). The tabs below cover NVIDIA installation and preparation of the As
-<Tab title="Python (pip / uv)">
+<Tab title="NVIDIA Python (pip / uv)">
@@ -32,21 +32,64 @@ Run the **Python** output of the command panel below in that environment.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/tencent/hy3.jsx` modified +72/-14; `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx` modified +1/-0; `docs/cookbook/autoregressive/Tencent/Hy3.mdx` modified +216/-12
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/tencent/hy3.jsx`, `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs/cookbook/autoregressive/Tencent/Hy3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56350 - [Doc] [NPU] Cookbook: Add Ascend recipes for Hy3 Preview and Qwen3 BF16

- 链接: https://github.com/sgl-project/sglang/pull/56350
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs/src/snippets/configs/tencent/hy3-preview.jsx`；关联提交 `28b19e6e9c34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+265/-205，可读 patch 558 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/tencent/hy3-preview.jsx` added +141/-0 (141 lines); hunks: -0,0 +1,141；`docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +52/-2 (54 lines); hunks: -84,9 +84,59 @@ This section provides deployment configurations optimized for...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/tencent/hy3-preview.jsx` added +141/-0 (141 lines); hunks: -0,0 +1,141
  - `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +52/-2 (54 lines); hunks: -84,9 +84,59 @@ This section provides deployment configurations optimized for...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/tencent/hy3-preview.jsx
@@ -0,0 +1,141 @@
+const model = "tencent/Hy3-preview";
+const nvidia = [
+  { hw: "h200", tp: 8 },
+  { hw: "b200", tp: 8, blackwell: true },
+  { hw: "b300", tp: 4, blackwell: true },
+  { hw: "gb300", tp: 4, blackwell: true },
diff -- docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx
@@ -84,9 +84,59 @@ This section provides deployment configurations optimized for different hardware
-import { Hunyuan3PreviewDeployment } from '/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx'
+import { Deployment } from "/src/snippets/_deployment.jsx";
+import { config as previewConfig } from "/src/snippets/configs/tencent/hy3-preview.jsx";
-<Hunyuan3PreviewDeployment />
+<Deployment config={previewConfig} />
+<a id="ascend-setup" />
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/tencent/hy3-preview.jsx` added +141/-0; `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +52/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/tencent/hy3-preview.jsx`, `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
