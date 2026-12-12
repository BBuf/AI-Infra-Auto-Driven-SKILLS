# SGLang Hunyuan3 Preview Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` | [#36823](https://github.com/sgl-project/sglang/pull/36823), [#56350](https://github.com/sgl-project/sglang/pull/56350) |
| `docs/cookbook/autoregressive/Tencent/Hy3.mdx` | [#38691](https://github.com/sgl-project/sglang/pull/38691) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` | [#30223](https://github.com/sgl-project/sglang/pull/30223) |
| `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx` | [#38691](https://github.com/sgl-project/sglang/pull/38691) |
| `docs/src/snippets/configs/tencent/hy3-preview.jsx` | [#56350](https://github.com/sgl-project/sglang/pull/56350) |
| `docs/src/snippets/configs/tencent/hy3.jsx` | [#38691](https://github.com/sgl-project/sglang/pull/38691) |
| `python/sglang/cli/_commands/tencent--Hy3-FP8.json` | no retained PR matched this path |
| `python/sglang/cli/_commands/tencent--Hy3.json` | no retained PR matched this path |
| `python/sglang/srt/function_call/hunyuan_detector.py` | [#23533](https://github.com/sgl-project/sglang/pull/23533) |
| `test/registered/unit/function_call/test_hunyuan_detector.py` | [#23533](https://github.com/sgl-project/sglang/pull/23533) |

## PR Coverage Summary

- Git timeline checked through [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2) on 2026-12-12
- Git-traced PRs: 5
- Extra PRs preserved from existing docs: 2
- Total PRs in this document: 7
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-04-23 | [#23532](https://github.com/sgl-project/sglang/pull/23532) | merged | docs: add Hunyuan 3 Preview cookbook | `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx`, `docs_new/docs.json` |
| 2026-04-24 | [#23533](https://github.com/sgl-project/sglang/pull/23533) | merged | support Hy3 preview | `test/registered/unit/function_call/test_hunyuan_detector.py`, `python/sglang/srt/function_call/hunyuan_detector.py` |
| 2026-07-06 | [#30201](https://github.com/sgl-project/sglang/pull/30201) | merged | cookbook: add Hunyuan 3 (Hy3) Day-0 page | `docs_new/src/snippets/configs/tencent/hy3.jsx`, `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx` |
| 2026-08-11 | [#30223](https://github.com/sgl-project/sglang/pull/30223) | merged | Add Hunyuan3 On Ascend Doc | `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` |
| 2026-08-28 | [#36823](https://github.com/sgl-project/sglang/pull/36823) | merged | [Docs] Rename Tencent cookbook page titles to "Hy4 preview" / "Hy3 preview" | `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` |
| 2026-12-07 | [#38691](https://github.com/sgl-project/sglang/pull/38691) | merged | [Doc] [NPU] hy3: Add Ascend A3 deployment to the cookbook | `docs/src/snippets/configs/tencent/hy3.jsx`, `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs/cookbook/autoregressive/Tencent/Hy3.mdx` |
| 2026-12-09 | [#56350](https://github.com/sgl-project/sglang/pull/56350) | merged | [Doc] [NPU] Cookbook: Add Ascend recipes for Hy3 Preview and Qwen3 BF16 | `docs/src/snippets/configs/tencent/hy3-preview.jsx`, `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` |

## Per-PR Diff Audit Cards

### PR #23532 - docs: add Hunyuan 3 Preview cookbook

- Link: https://github.com/sgl-project/sglang/pull/23532
- Status/date: merged / 2026-04-23
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +707/-0, 716 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "docs: add Hunyuan 3 Preview cookbook"; model line: Hunyuan3 Preview; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx`, `docs_new/docs.json`; technical summary: Covers "docs: add Hunyuan 3 Preview cookbook"; the main implementation surface is `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx`, `docs_new/docs.json`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` added +527/-0 (527 lines); hunks: -0,0 +1,527; symbols: GPUs, touching `GPUs`; `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` added +174/-0 (174 lines); hunks: -0,0 +1,174; symbols: GPUs, touching `GPUs`; `docs_new/docs.json` modified +6/-0 (6 lines); hunks: -1067,6 +1067,12.
- Code diff details:
  - `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` added +527/-0 (527 lines); hunks: -0,0 +1,527; symbols: GPUs
  - `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` added +174/-0 (174 lines); hunks: -0,0 +1,174; symbols: GPUs
  - `docs_new/docs.json` modified +6/-0 (6 lines); hunks: -1067,6 +1067,12
- Key code excerpts:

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

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` added +527/-0; `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` added +174/-0; `docs_new/docs.json` modified +6/-0
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/docs.json`, `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #23533 - support Hy3 preview

- Link: https://github.com/sgl-project/sglang/pull/23533
- Status/date: merged / 2026-04-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/hunyuan_detector.py`, `test/registered/unit/function_call/test_hunyuan_detector.py`; associated commits `6d038614760f`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 25 files, +4095/-3, 4205 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "support Hy3 preview"; model line: Hunyuan3 Preview; category: docs/tests/CI; main diff: `test/registered/unit/function_call/test_hunyuan_detector.py`, `python/sglang/srt/function_call/hunyuan_detector.py`; technical summary: Covers "support Hy3 preview"; the main implementation surface is `test/registered/unit/function_call/test_hunyuan_detector.py`, `python/sglang/srt/function_call/hunyuan_detector.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/unit/function_call/test_hunyuan_detector.py` added +733/-0 (733 lines); hunks: -0,0 +1,733; symbols: _make_tools, TestHunyuanDetectorHasToolCall, setUp, test_has_tool_call_true, touching `_make_tools, TestHunyuanDetectorHasToolCall, setUp`; `python/sglang/srt/function_call/hunyuan_detector.py` added +476/-0 (476 lines); hunks: -0,0 +1,476; symbols: HunyuanDetector, __init__, _normalize_type, _get_arg_schema, touching `HunyuanDetector, __init__, _normalize_type`.
- Code diff details:
  - `test/registered/unit/function_call/test_hunyuan_detector.py` added +733/-0 (733 lines); hunks: -0,0 +1,733; symbols: _make_tools, TestHunyuanDetectorHasToolCall, setUp, test_has_tool_call_true
  - `python/sglang/srt/function_call/hunyuan_detector.py` added +476/-0 (476 lines); hunks: -0,0 +1,476; symbols: HunyuanDetector, __init__, _normalize_type, _get_arg_schema
- Key code excerpts:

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

- Reviewed files:
  - tests: `test/registered/unit/function_call/test_hunyuan_detector.py` added +733/-0
  - runtime: `python/sglang/srt/function_call/hunyuan_detector.py` added +476/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/entrypoints/openai/test_serving_chat.py`, `test/registered/unit/function_call/test_hunyuan_detector.py`, `test/registered/unit/parser/test_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #30201 - cookbook: add Hunyuan 3 (Hy3) Day-0 page

- Link: https://github.com/sgl-project/sglang/pull/30201
- Status/date: merged / 2026-07-06
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +944/-2, 970 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "cookbook: add Hunyuan 3 (Hy3) Day-0 page"; model line: Hunyuan3 Preview; category: docs/tests/CI; main diff: `docs_new/src/snippets/configs/tencent/hy3.jsx`, `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx`; technical summary: Covers "cookbook: add Hunyuan 3 (Hy3) Day-0 page"; the main implementation surface is `docs_new/src/snippets/configs/tencent/hy3.jsx`, `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/configs/tencent/hy3.jsx` added +546/-0 (546 lines); hunks: -0,0 +1,546; `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx` added +26/-0 (26 lines); hunks: -0,0 +1,26; `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx` added +370/-0 (370 lines); hunks: -0,0 +1,370; `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -136,7 +136,7 @@ metatags:.
- Code diff details:
  - `docs_new/src/snippets/configs/tencent/hy3.jsx` added +546/-0 (546 lines); hunks: -0,0 +1,546
  - `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx` added +26/-0 (26 lines); hunks: -0,0 +1,26
  - `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx` added +370/-0 (370 lines); hunks: -0,0 +1,370
  - `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -136,7 +136,7 @@ metatags:
  - `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6
- Key code excerpts:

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

- Reviewed files:
  - docs: `docs_new/src/snippets/configs/tencent/hy3.jsx` added +546/-0; `docs_new/src/snippets/configs/tencent/hy3-benchmarks.jsx` added +26/-0; `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx` added +370/-0; `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1; `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +0/-1; `docs_new/docs.json` modified +1/-0
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs_new/cookbook/autoregressive/Tencent/Hy3.mdx`, `docs_new/cookbook/autoregressive/intro.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #30223 - Add Hunyuan3 On Ascend Doc

- Link: https://github.com/sgl-project/sglang/pull/30223
- Status/date: merged / 2026-08-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx`; associated commits `f148eb6e6ea5`
- Diff scope read: GitHub Pull Request files API returned 2 files, +389/-0, 397 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add Hunyuan3 On Ascend Doc"; model line: Hunyuan3 Preview; category: docs/tests/CI; main diff: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx`; technical summary: Covers "Add Hunyuan3 On Ascend Doc"; the main implementation surface is `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` added +388/-0 (388 lines); hunks: -0,0 +1,388.
- Code diff details:
  - `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` added +388/-0 (388 lines); hunks: -0,0 +1,388
- Key code excerpts:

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

- Reviewed files:
  - docs: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx` added +388/-0
- Risk and verification: This is mostly docs/examples in `docs/docs.json`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/hy3.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #36823 - [Docs] Rename Tencent cookbook page titles to "Hy4 preview" / "Hy3 preview"

- Link: https://github.com/sgl-project/sglang/pull/36823
- Status/date: merged / 2026-08-28
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`; associated commits `989e51ba9c4c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +12/-12, 87 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +3/-3 (6 lines); hunks: -1,12 +1,12.
- Code diff details:
  - `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +3/-3 (6 lines); hunks: -1,12 +1,12
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +3/-3
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #38691 - [Doc] [NPU] hy3: Add Ascend A3 deployment to the cookbook

- Link: https://github.com/sgl-project/sglang/pull/38691
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Tencent/Hy3.mdx`, `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs/src/snippets/configs/tencent/hy3.jsx`; associated commits `673b454fc1d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +289/-26, 490 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/tencent/hy3.jsx` modified +72/-14 (86 lines); hunks: -13,7 +13,7; -37,6 +37,7 @@ export const config = {; `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx` modified +1/-0 (1 lines); hunks: -3,6 +3,7; `docs/cookbook/autoregressive/Tencent/Hy3.mdx` modified +216/-12 (228 lines); hunks: -10,11 +10,11 @@ modalities: [text]; -32,21 +32,64 @@ Run the **Python** output of the command panel below in that....
- Code diff details:
  - `docs/src/snippets/configs/tencent/hy3.jsx` modified +72/-14 (86 lines); hunks: -13,7 +13,7; -37,6 +37,7 @@ export const config = {
  - `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx` modified +1/-0 (1 lines); hunks: -3,6 +3,7
  - `docs/cookbook/autoregressive/Tencent/Hy3.mdx` modified +216/-12 (228 lines); hunks: -10,11 +10,11 @@ modalities: [text]; -32,21 +32,64 @@ Run the **Python** output of the command panel below in that...
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/tencent/hy3.jsx` modified +72/-14; `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx` modified +1/-0; `docs/cookbook/autoregressive/Tencent/Hy3.mdx` modified +216/-12
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/tencent/hy3.jsx`, `docs/src/snippets/configs/tencent/hy3-benchmarks.jsx`, `docs/cookbook/autoregressive/Tencent/Hy3.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #56350 - [Doc] [NPU] Cookbook: Add Ascend recipes for Hy3 Preview and Qwen3 BF16

- Link: https://github.com/sgl-project/sglang/pull/56350
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs/src/snippets/configs/tencent/hy3-preview.jsx`; associated commits `28b19e6e9c34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +265/-205, 558 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/tencent/hy3-preview.jsx` added +141/-0 (141 lines); hunks: -0,0 +1,141; `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +52/-2 (54 lines); hunks: -84,9 +84,59 @@ This section provides deployment configurations optimized for....
- Code diff details:
  - `docs/src/snippets/configs/tencent/hy3-preview.jsx` added +141/-0 (141 lines); hunks: -0,0 +1,141
  - `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +52/-2 (54 lines); hunks: -84,9 +84,59 @@ This section provides deployment configurations optimized for...
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/tencent/hy3-preview.jsx` added +141/-0; `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx` modified +52/-2
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/tencent/hy3-preview.jsx`, `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
