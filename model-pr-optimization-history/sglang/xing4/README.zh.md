# SGLang Xing 4.0 模型 PR 优化历史

## 流水线并行只加载本级的 mHC 权重

[Xing 4.0 PR #53906](https://github.com/sgl-project/sglang/pull/53906) 于 2026-12-06 UTC 合并。已读完模型加载器和新增 CPU 单测的全部 179 行 diff，涉及 2 个文件，+160/−0。

加载器单独处理 `attn_hc` 和 `ffn_hc`。开启 PP 后，其他级的层在本级只是占位符，直接到本地参数表中查每个检查点键会报错。补丁在多级 PP 时先执行 `hc_weights = filter_pp_weights(hc_weights, self.start_layer, self.end_layer)`。本级未知的 mHC 键以及 PP1 下越界的层号仍会报错。单测分别模拟两层模型的两个 rank，覆盖带和不带 `model.` 的参数名，并检查普通权重能够正常加载。它验证的是 CPU 权重加载；推理等价性还需要比较分布式输出。[加载器](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/xing4_0.py#L756-L785) · [回归测试](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/test/registered/unit/models/test_xing4_0_weight_loading.py)

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `python/sglang/srt/configs/xing4_0.py` | [#39793](https://github.com/sgl-project/sglang/pull/39793) |
| `python/sglang/srt/function_call/xing4_0_detector.py` | [#39793](https://github.com/sgl-project/sglang/pull/39793), [#53115](https://github.com/sgl-project/sglang/pull/53115), [#53647](https://github.com/sgl-project/sglang/pull/53647) |
| `python/sglang/srt/models/xing4_0.py` | [#39793](https://github.com/sgl-project/sglang/pull/39793), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#49189](https://github.com/sgl-project/sglang/pull/49189), [#53906](https://github.com/sgl-project/sglang/pull/53906), [#55054](https://github.com/sgl-project/sglang/pull/55054) |
| `test/registered/moe/test_xing4_0_model.py` | [#39793](https://github.com/sgl-project/sglang/pull/39793), [#53620](https://github.com/sgl-project/sglang/pull/53620), [#53957](https://github.com/sgl-project/sglang/pull/53957) |
| `test/registered/unit/function_call/test_xing4_0_detector.py` | [#53115](https://github.com/sgl-project/sglang/pull/53115), [#53964](https://github.com/sgl-project/sglang/pull/53964) |
| `test/registered/unit/models/test_xing4_0_weight_loading.py` | [#53906](https://github.com/sgl-project/sglang/pull/53906) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 10
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 10
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-11-05 | [#39793](https://github.com/sgl-project/sglang/pull/39793) | merged | [Feat] xing4_0: Add model support | `python/sglang/srt/models/xing4_0.py`, `python/sglang/srt/function_call/xing4_0_detector.py`, `python/sglang/srt/configs/xing4_0.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/xing4_0.py` |
| 2026-11-13 | [#49189](https://github.com/sgl-project/sglang/pull/49189) | merged | [Refactor] cleanup: Prune dead code and env vars, fix silent failures found by the code-cleanup skill | `python/sglang/srt/models/xing4_0.py` |
| 2026-11-27 | [#53115](https://github.com/sgl-project/sglang/pull/53115) | merged | [Feat] xing4_0: Forward unknown tool calls and number calls by response order | `test/registered/unit/function_call/test_xing4_0_detector.py`, `python/sglang/srt/function_call/xing4_0_detector.py` |
| 2026-11-28 | [#53647](https://github.com/sgl-project/sglang/pull/53647) | merged | [Perf] xing4_0: Cache tool indices across streaming tool blocks | `python/sglang/srt/function_call/xing4_0_detector.py` |
| 2026-11-30 | [#53964](https://github.com/sgl-project/sglang/pull/53964) | merged | [Test] unit: Trim the per-commit CPU unit suite to high-signal tests | `test/registered/unit/function_call/test_xing4_0_detector.py` |
| 2026-12-03 | [#55054](https://github.com/sgl-project/sglang/pull/55054) | merged | [Refactor] moe: Retire the draft MoE swap contexts and read per-model values in a model scope | `python/sglang/srt/models/xing4_0.py` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/moe/test_xing4_0_model.py` |
| 2026-12-06 | [#53906](https://github.com/sgl-project/sglang/pull/53906) | merged | [Fix] xing4_0: Skip out-of-stage mHC weights during pipeline parallel loading | `test/registered/unit/models/test_xing4_0_weight_loading.py`, `python/sglang/srt/models/xing4_0.py` |
| 2026-12-14 | [#53620](https://github.com/sgl-project/sglang/pull/53620) | merged | [CI] xing4_0: Move test_xing4_0_model from base-b to nightly | `test/registered/moe/test_xing4_0_model.py` |

## 逐 PR diff 审计卡

### PR #39793 - [Feat] xing4_0: Add model support

- 链接: https://github.com/sgl-project/sglang/pull/39793
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/xing4_0.py`, `python/sglang/srt/function_call/xing4_0_detector.py`, `python/sglang/srt/models/xing4_0.py`, `test/registered/moe/test_xing4_0_model.py`；关联提交 `242d15673ec7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+1314/-1，可读 patch 1520 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/xing4_0.py` added +813/-0 (813 lines); hunks: -0,0 +1,813; symbols: mHCModule, __init__, finalize, hc_pre，涉及 `mHCModule, __init__, finalize`；`python/sglang/srt/function_call/xing4_0_detector.py` added +251/-0 (251 lines); hunks: -0,0 +1,251; symbols: _tool_parameters, _iter_tool_names, _is_string_type, _deserialize，涉及 `_tool_parameters, _iter_tool_names, _is_string_type`；`python/sglang/srt/configs/xing4_0.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: Xing4_0Config，涉及 `Xing4_0Config`；`test/registered/moe/test_xing4_0_model.py` added +66/-0 (66 lines); hunks: -0,0 +1,66; symbols: TestXing4_0, setUpClass, tearDownClass, test_gsm8k，涉及 `TestXing4_0, setUpClass, tearDownClass`。
- 代码 diff 细节:
  - `python/sglang/srt/models/xing4_0.py` added +813/-0 (813 lines); hunks: -0,0 +1,813; symbols: mHCModule, __init__, finalize, hc_pre
  - `python/sglang/srt/function_call/xing4_0_detector.py` added +251/-0 (251 lines); hunks: -0,0 +1,251; symbols: _tool_parameters, _iter_tool_names, _is_string_type, _deserialize
  - `python/sglang/srt/configs/xing4_0.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: Xing4_0Config
  - `test/registered/moe/test_xing4_0_model.py` added +66/-0 (66 lines); hunks: -0,0 +1,66; symbols: TestXing4_0, setUpClass, tearDownClass, test_gsm8k
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/xing4_0.py
@@ -0,0 +1,813 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/function_call/xing4_0_detector.py
@@ -0,0 +1,251 @@
+"""Tool call detector for Xing4_0 models.
+Supports two tool-call formats inside special tool blocks:
+1. **JSON** - a JSON object with "name" and "arguments" fields.
+2. **Tag-based** - func name followed by param_key/param_value tags.
+Usage: ``--enable-auto-tool-choice --tool-call-parser xing4_0``
+"""
diff -- python/sglang/srt/configs/xing4_0.py
@@ -0,0 +1,77 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/xing4_0.py` added +813/-0; `python/sglang/srt/function_call/xing4_0_detector.py` added +251/-0; `python/sglang/srt/configs/xing4_0.py` added +77/-0
  - tests: `test/registered/moe/test_xing4_0_model.py` added +66/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/moe/test_xing4_0_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/xing4_0.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/xing4_0.py` modified +3/-1 (4 lines); hunks: -51,6 +51,8; -61,7 +63,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/xing4_0.py` modified +3/-1 (4 lines); hunks: -51,6 +51,8; -61,7 +63,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/xing4_0.py
@@ -51,6 +51,8 @@
+from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.layer_list import make_layers
@@ -61,7 +63,7 @@
-from sglang.srt.utils import add_prefix, is_npu, make_layers
+from sglang.srt.utils import is_npu
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/xing4_0.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/xing4_0.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49189 - [Refactor] cleanup: Prune dead code and env vars, fix silent failures found by the code-cleanup skill

- 链接: https://github.com/sgl-project/sglang/pull/49189
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/xing4_0.py`；关联提交 `f9b90d33e2c6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 259 个文件，+1062/-5140，可读 patch 9456 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/xing4_0.py` modified +0/-1 (1 lines); hunks: -342,7 +342,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/xing4_0.py` modified +0/-1 (1 lines); hunks: -342,7 +342,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/xing4_0.py
@@ -342,7 +342,6 @@ def __init__(
-        is_next_layer_sparse = self._is_layer_sparse(layer_id + 1)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/xing4_0.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/xing4_0.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53115 - [Feat] xing4_0: Forward unknown tool calls and number calls by response order

- 链接: https://github.com/sgl-project/sglang/pull/53115
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/xing4_0_detector.py`, `test/registered/unit/function_call/test_xing4_0_detector.py`；关联提交 `963675078b11`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+386/-25，可读 patch 478 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_xing4_0_detector.py` added +348/-0 (348 lines); hunks: -0,0 +1,348; symbols: _tag_call, _json_call, _raw_call, _tools，涉及 `_tag_call, _json_call, _raw_call`；`python/sglang/srt/function_call/xing4_0_detector.py` modified +38/-25 (63 lines); hunks: -15,6 +15,7; -86,18 +87,19 @@ def _deserialize(value: str) -> Any:; symbols: _deserialize, _json_arguments, _mapping_arguments, _split_payload，涉及 `_deserialize, _json_arguments, _mapping_arguments`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_xing4_0_detector.py` added +348/-0 (348 lines); hunks: -0,0 +1,348; symbols: _tag_call, _json_call, _raw_call, _tools
  - `python/sglang/srt/function_call/xing4_0_detector.py` modified +38/-25 (63 lines); hunks: -15,6 +15,7; -86,18 +87,19 @@ def _deserialize(value: str) -> Any:; symbols: _deserialize, _json_arguments, _mapping_arguments, _split_payload
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_xing4_0_detector.py
@@ -0,0 +1,348 @@
+"""Unit tests for Xing4_0Detector - no server, no model loading."""
+import json
+import unittest
+from sglang.srt.entrypoints.openai.protocol import Function, Tool
+from sglang.srt.environ import envs
+from sglang.srt.function_call.function_call_parser import FunctionCallParser
diff -- python/sglang/srt/function_call/xing4_0_detector.py
@@ -15,6 +15,7 @@
+from sglang.srt.environ import envs
@@ -86,18 +87,19 @@ def _deserialize(value: str) -> Any:
-def _json_arguments(value: str) -> Dict[str, Any]:
-    parsed = _deserialize(value)
-    if not isinstance(parsed, Mapping):
-        return {}
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_xing4_0_detector.py` added +348/-0
  - runtime: `python/sglang/srt/function_call/xing4_0_detector.py` modified +38/-25
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_xing4_0_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53647 - [Perf] xing4_0: Cache tool indices across streaming tool blocks

- 链接: https://github.com/sgl-project/sglang/pull/53647
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/xing4_0_detector.py`；关联提交 `41856be89e3a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-1，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/xing4_0_detector.py` modified +4/-1 (5 lines); hunks: -178,6 +178,7 @@ def __init__(self):; -188,7 +189,9 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: __init__, has_tool_call, detect_and_parse，涉及 `__init__, has_tool_call, detect_and_parse`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/xing4_0_detector.py` modified +4/-1 (5 lines); hunks: -178,6 +178,7 @@ def __init__(self):; -188,7 +189,9 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: __init__, has_tool_call, detect_and_parse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/xing4_0_detector.py
@@ -178,6 +178,7 @@ def __init__(self):
+        self._tool_indices = None
@@ -188,7 +189,9 @@ def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult
-        tool_indices = self._get_tool_indices(tools)
+        if self._tool_indices is None:
+            self._tool_indices = self._get_tool_indices(tools)
+        tool_indices = self._tool_indices
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/xing4_0_detector.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/xing4_0_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- 链接: https://github.com/sgl-project/sglang/pull/53964
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_xing4_0_detector.py`；关联提交 `356e47594239`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 982 个文件，+475/-152267，可读 patch 165295 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_xing4_0_detector.py` modified +0/-78 (78 lines); hunks: -5,7 +5,6; -81,9 +80,6 @@ class TestXing4_0DetectorNonStream(CustomTestCase):; symbols: TestXing4_0DetectorNonStream, setUp, test_parser_is_registered, test_tag_format_parses_arguments_and_declared_types，涉及 `TestXing4_0DetectorNonStream, setUp, test_parser_is_registered`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_xing4_0_detector.py` modified +0/-78 (78 lines); hunks: -5,7 +5,6; -81,9 +80,6 @@ class TestXing4_0DetectorNonStream(CustomTestCase):; symbols: TestXing4_0DetectorNonStream, setUp, test_parser_is_registered, test_tag_format_parses_arguments_and_declared_types
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_xing4_0_detector.py
@@ -5,7 +5,6 @@
-from sglang.srt.function_call.function_call_parser import FunctionCallParser
@@ -81,9 +80,6 @@ class TestXing4_0DetectorNonStream(CustomTestCase):
-    def test_parser_is_registered(self):
-        self.assertIs(FunctionCallParser.ToolCallParserEnum["xing4_0"], Xing4_0Detector)
@@ -147,46 +143,6 @@ def test_empty_name_is_skipped_even_when_forwarding(self):
-    def test_declared_name_json_format_is_supported(self):
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_xing4_0_detector.py` modified +0/-78
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_xing4_0_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55054 - [Refactor] moe: Retire the draft MoE swap contexts and read per-model values in a model scope

- 链接: https://github.com/sgl-project/sglang/pull/55054
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/xing4_0.py`；关联提交 `652b1cd65a49`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 84 个文件，+1286/-622，可读 patch 4001 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/xing4_0.py` modified +2/-1 (3 lines); hunks: -250,6 +250,7 @@ def __init__(; -498,7 +499,7 @@ def op_comm_prepare_attn(; symbols: __init__, op_comm_prepare_attn，涉及 `__init__, op_comm_prepare_attn`。
- 代码 diff 细节:
  - `python/sglang/srt/models/xing4_0.py` modified +2/-1 (3 lines); hunks: -250,6 +250,7 @@ def __init__(; -498,7 +499,7 @@ def op_comm_prepare_attn(; symbols: __init__, op_comm_prepare_attn
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/xing4_0.py
@@ -250,6 +250,7 @@ def __init__(
+        self.moe_a2a_backend = get_moe_a2a_backend()
@@ -498,7 +499,7 @@ def op_comm_prepare_attn(
-        if get_moe_a2a_backend().is_mori():
+        if self.moe_a2a_backend.is_mori():
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/xing4_0.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/xing4_0.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53957 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/53957
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/moe/test_xing4_0_model.py`；关联提交 `22a8bda2c80b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1259 个文件，+1284/-1284，可读 patch 11371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/moe/test_xing4_0_model.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7; symbols: TestXing4_0，涉及 `TestXing4_0`。
- 代码 diff 细节:
  - `test/registered/moe/test_xing4_0_model.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7; symbols: TestXing4_0
- 关键代码摘录:

```diff
diff -- test/registered/moe/test_xing4_0_model.py
@@ -11,7 +11,7 @@
-register_cuda_ci(est_time=240, stage="base-b", runner_config="2-gpu-large")
+register_cuda_ci(est_time=283, stage="base-b", runner_config="2-gpu-large")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/moe/test_xing4_0_model.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/moe/test_xing4_0_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53906 - [Fix] xing4_0: Skip out-of-stage mHC weights during pipeline parallel loading

- 链接: https://github.com/sgl-project/sglang/pull/53906
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/xing4_0.py`, `test/registered/unit/models/test_xing4_0_weight_loading.py`；关联提交 `f13bb0e00f01`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+160/-0，可读 patch 170 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_xing4_0_weight_loading.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: _tiny_config, _pp_group, _mhc_tensors, TestXing4_0PipelineWeightLoading，涉及 `_tiny_config, _pp_group, _mhc_tensors`；`python/sglang/srt/models/xing4_0.py` modified +6/-0 (6 lines); hunks: -763,8 +763,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_xing4_0_weight_loading.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: _tiny_config, _pp_group, _mhc_tensors, TestXing4_0PipelineWeightLoading
  - `python/sglang/srt/models/xing4_0.py` modified +6/-0 (6 lines); hunks: -763,8 +763,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_xing4_0_weight_loading.py
@@ -0,0 +1,154 @@
+"""Unit tests for Xing4_0 checkpoint weight loading."""
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
+from sglang.test.ci.ci_register import register_cpu_ci
diff -- python/sglang/srt/models/xing4_0.py
@@ -763,8 +763,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
+        from sglang.srt.model_loader.auto_loader import filter_pp_weights
+        if self.pp_group.world_size > 1:
+            # PP stages own a layer subset. Without PP the filter would also
+            # swallow layer ids past the last layer, which must stay an error.
+            hc_weights = filter_pp_weights(hc_weights, self.start_layer, self.end_layer)
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_xing4_0_weight_loading.py` added +154/-0
  - runtime: `python/sglang/srt/models/xing4_0.py` modified +6/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_xing4_0_weight_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53620 - [CI] xing4_0: Move test_xing4_0_model from base-b to nightly

- 链接: https://github.com/sgl-project/sglang/pull/53620
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/moe/test_xing4_0_model.py`；关联提交 `29e515d875b2`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+4/-3，可读补丁 30 行。

- `test/registered/moe/test_xing4_0_model.py` modified +4/-3 (7 lines); hunks: -1,17 +1,17; -38,7 +38,8 @@ def setUpClass(cls):; symbols: TestXing4_0, setUpClass, tearDownClass, test_gsm8k

```diff
diff -- test/registered/moe/test_xing4_0_model.py
@@ -1,17 +1,17 @@
-from sglang.srt.utils import kill_process_tree
+    terminate_and_kill_process_tree,
-register_cuda_ci(est_time=283, stage="base-b", runner_config="2-gpu-large")
+register_cuda_ci(est_time=283, stage="nightly", runner_config="2-gpu-large")
@@ -38,7 +38,8 @@ def setUpClass(cls):
-        kill_process_tree(cls.process.pid)
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
