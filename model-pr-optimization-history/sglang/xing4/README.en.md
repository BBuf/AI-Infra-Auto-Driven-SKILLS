# SGLang Xing 4.0 Model PR Optimization History

## Loading mHC weights on the owning pipeline stage

[Xing 4.0 PR #53906](https://github.com/sgl-project/sglang/pull/53906) merged on 2026-12-06 UTC. Reviewed the entire 179-line diff across the model loader and its new CPU unit test (two files, +160/−0).

The custom loader consumes `attn_hc` and `ffn_hc` parameters separately. Under PP, other stages' layers are placeholders, so looking up every such checkpoint key in local named parameters fails. With multiple stages the loader applies `hc_weights = filter_pp_weights(hc_weights, self.start_layer, self.end_layer)` before lookup. Unrecognized local keys still raise, as do out-of-range keys at PP1. The test exercises both ranks of a two-layer model, checks local weights with either prefix spelling and checks ordinary parameters survive the filtering. It covers CPU weight loading; compare distributed outputs separately for inference equivalence. [Loader](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/xing4_0.py#L756-L785) · [Regression test](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/test/registered/unit/models/test_xing4_0_weight_loading.py)

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `python/sglang/srt/configs/xing4_0.py` | [#39793](https://github.com/sgl-project/sglang/pull/39793) |
| `python/sglang/srt/function_call/xing4_0_detector.py` | [#39793](https://github.com/sgl-project/sglang/pull/39793), [#53115](https://github.com/sgl-project/sglang/pull/53115), [#53647](https://github.com/sgl-project/sglang/pull/53647) |
| `python/sglang/srt/models/xing4_0.py` | [#39793](https://github.com/sgl-project/sglang/pull/39793), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#49189](https://github.com/sgl-project/sglang/pull/49189), [#53906](https://github.com/sgl-project/sglang/pull/53906), [#55054](https://github.com/sgl-project/sglang/pull/55054) |
| `test/registered/moe/test_xing4_0_model.py` | [#39793](https://github.com/sgl-project/sglang/pull/39793), [#53620](https://github.com/sgl-project/sglang/pull/53620), [#53957](https://github.com/sgl-project/sglang/pull/53957) |
| `test/registered/unit/function_call/test_xing4_0_detector.py` | [#53115](https://github.com/sgl-project/sglang/pull/53115), [#53964](https://github.com/sgl-project/sglang/pull/53964) |
| `test/registered/unit/models/test_xing4_0_weight_loading.py` | [#53906](https://github.com/sgl-project/sglang/pull/53906) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 10
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 10
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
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

## Per-PR Diff Audit Cards

### PR #39793 - [Feat] xing4_0: Add model support

- Link: https://github.com/sgl-project/sglang/pull/39793
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/xing4_0.py`, `python/sglang/srt/function_call/xing4_0_detector.py`, `python/sglang/srt/models/xing4_0.py`, `test/registered/moe/test_xing4_0_model.py`; associated commits `242d15673ec7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +1314/-1, 1520 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/xing4_0.py` added +813/-0 (813 lines); hunks: -0,0 +1,813; symbols: mHCModule, __init__, finalize, hc_pre, touching `mHCModule, __init__, finalize`; `python/sglang/srt/function_call/xing4_0_detector.py` added +251/-0 (251 lines); hunks: -0,0 +1,251; symbols: _tool_parameters, _iter_tool_names, _is_string_type, _deserialize, touching `_tool_parameters, _iter_tool_names, _is_string_type`; `python/sglang/srt/configs/xing4_0.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: Xing4_0Config, touching `Xing4_0Config`; `test/registered/moe/test_xing4_0_model.py` added +66/-0 (66 lines); hunks: -0,0 +1,66; symbols: TestXing4_0, setUpClass, tearDownClass, test_gsm8k, touching `TestXing4_0, setUpClass, tearDownClass`.
- Code diff details:
  - `python/sglang/srt/models/xing4_0.py` added +813/-0 (813 lines); hunks: -0,0 +1,813; symbols: mHCModule, __init__, finalize, hc_pre
  - `python/sglang/srt/function_call/xing4_0_detector.py` added +251/-0 (251 lines); hunks: -0,0 +1,251; symbols: _tool_parameters, _iter_tool_names, _is_string_type, _deserialize
  - `python/sglang/srt/configs/xing4_0.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: Xing4_0Config
  - `test/registered/moe/test_xing4_0_model.py` added +66/-0 (66 lines); hunks: -0,0 +1,66; symbols: TestXing4_0, setUpClass, tearDownClass, test_gsm8k
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/xing4_0.py` added +813/-0; `python/sglang/srt/function_call/xing4_0_detector.py` added +251/-0; `python/sglang/srt/configs/xing4_0.py` added +77/-0
  - tests: `test/registered/moe/test_xing4_0_model.py` added +66/-0
- Risk and verification: The selected diff files include tests in `test/registered/moe/test_xing4_0_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/xing4_0.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/xing4_0.py` modified +3/-1 (4 lines); hunks: -51,6 +51,8; -61,7 +63,7.
- Code diff details:
  - `python/sglang/srt/models/xing4_0.py` modified +3/-1 (4 lines); hunks: -51,6 +51,8; -61,7 +63,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/xing4_0.py
@@ -51,6 +51,8 @@
+from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.layer_list import make_layers
@@ -61,7 +63,7 @@
-from sglang.srt.utils import add_prefix, is_npu, make_layers
+from sglang.srt.utils import is_npu
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/xing4_0.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/xing4_0.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49189 - [Refactor] cleanup: Prune dead code and env vars, fix silent failures found by the code-cleanup skill

- Link: https://github.com/sgl-project/sglang/pull/49189
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/xing4_0.py`; associated commits `f9b90d33e2c6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 259 files, +1062/-5140, 9456 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/xing4_0.py` modified +0/-1 (1 lines); hunks: -342,7 +342,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/xing4_0.py` modified +0/-1 (1 lines); hunks: -342,7 +342,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/xing4_0.py
@@ -342,7 +342,6 @@ def __init__(
-        is_next_layer_sparse = self._is_layer_sparse(layer_id + 1)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/xing4_0.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/xing4_0.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53115 - [Feat] xing4_0: Forward unknown tool calls and number calls by response order

- Link: https://github.com/sgl-project/sglang/pull/53115
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/xing4_0_detector.py`, `test/registered/unit/function_call/test_xing4_0_detector.py`; associated commits `963675078b11`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +386/-25, 478 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_xing4_0_detector.py` added +348/-0 (348 lines); hunks: -0,0 +1,348; symbols: _tag_call, _json_call, _raw_call, _tools, touching `_tag_call, _json_call, _raw_call`; `python/sglang/srt/function_call/xing4_0_detector.py` modified +38/-25 (63 lines); hunks: -15,6 +15,7; -86,18 +87,19 @@ def _deserialize(value: str) -> Any:; symbols: _deserialize, _json_arguments, _mapping_arguments, _split_payload, touching `_deserialize, _json_arguments, _mapping_arguments`.
- Code diff details:
  - `test/registered/unit/function_call/test_xing4_0_detector.py` added +348/-0 (348 lines); hunks: -0,0 +1,348; symbols: _tag_call, _json_call, _raw_call, _tools
  - `python/sglang/srt/function_call/xing4_0_detector.py` modified +38/-25 (63 lines); hunks: -15,6 +15,7; -86,18 +87,19 @@ def _deserialize(value: str) -> Any:; symbols: _deserialize, _json_arguments, _mapping_arguments, _split_payload
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_xing4_0_detector.py` added +348/-0
  - runtime: `python/sglang/srt/function_call/xing4_0_detector.py` modified +38/-25
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_xing4_0_detector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53647 - [Perf] xing4_0: Cache tool indices across streaming tool blocks

- Link: https://github.com/sgl-project/sglang/pull/53647
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/xing4_0_detector.py`; associated commits `41856be89e3a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-1, 19 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/xing4_0_detector.py` modified +4/-1 (5 lines); hunks: -178,6 +178,7 @@ def __init__(self):; -188,7 +189,9 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: __init__, has_tool_call, detect_and_parse, touching `__init__, has_tool_call, detect_and_parse`.
- Code diff details:
  - `python/sglang/srt/function_call/xing4_0_detector.py` modified +4/-1 (5 lines); hunks: -178,6 +178,7 @@ def __init__(self):; -188,7 +189,9 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: __init__, has_tool_call, detect_and_parse
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/xing4_0_detector.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/xing4_0_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- Link: https://github.com/sgl-project/sglang/pull/53964
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_xing4_0_detector.py`; associated commits `356e47594239`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 982 files, +475/-152267, 165295 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_xing4_0_detector.py` modified +0/-78 (78 lines); hunks: -5,7 +5,6; -81,9 +80,6 @@ class TestXing4_0DetectorNonStream(CustomTestCase):; symbols: TestXing4_0DetectorNonStream, setUp, test_parser_is_registered, test_tag_format_parses_arguments_and_declared_types, touching `TestXing4_0DetectorNonStream, setUp, test_parser_is_registered`.
- Code diff details:
  - `test/registered/unit/function_call/test_xing4_0_detector.py` modified +0/-78 (78 lines); hunks: -5,7 +5,6; -81,9 +80,6 @@ class TestXing4_0DetectorNonStream(CustomTestCase):; symbols: TestXing4_0DetectorNonStream, setUp, test_parser_is_registered, test_tag_format_parses_arguments_and_declared_types
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_xing4_0_detector.py` modified +0/-78
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_xing4_0_detector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55054 - [Refactor] moe: Retire the draft MoE swap contexts and read per-model values in a model scope

- Link: https://github.com/sgl-project/sglang/pull/55054
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/xing4_0.py`; associated commits `652b1cd65a49`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 84 files, +1286/-622, 4001 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/xing4_0.py` modified +2/-1 (3 lines); hunks: -250,6 +250,7 @@ def __init__(; -498,7 +499,7 @@ def op_comm_prepare_attn(; symbols: __init__, op_comm_prepare_attn, touching `__init__, op_comm_prepare_attn`.
- Code diff details:
  - `python/sglang/srt/models/xing4_0.py` modified +2/-1 (3 lines); hunks: -250,6 +250,7 @@ def __init__(; -498,7 +499,7 @@ def op_comm_prepare_attn(; symbols: __init__, op_comm_prepare_attn
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/xing4_0.py
@@ -250,6 +250,7 @@ def __init__(
+        self.moe_a2a_backend = get_moe_a2a_backend()
@@ -498,7 +499,7 @@ def op_comm_prepare_attn(
-        if get_moe_a2a_backend().is_mori():
+        if self.moe_a2a_backend.is_mori():
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/xing4_0.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/xing4_0.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53957 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/53957
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/moe/test_xing4_0_model.py`; associated commits `22a8bda2c80b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1259 files, +1284/-1284, 11371 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/moe/test_xing4_0_model.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7; symbols: TestXing4_0, touching `TestXing4_0`.
- Code diff details:
  - `test/registered/moe/test_xing4_0_model.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7; symbols: TestXing4_0
- Key code excerpts:

```diff
diff -- test/registered/moe/test_xing4_0_model.py
@@ -11,7 +11,7 @@
-register_cuda_ci(est_time=240, stage="base-b", runner_config="2-gpu-large")
+register_cuda_ci(est_time=283, stage="base-b", runner_config="2-gpu-large")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/moe/test_xing4_0_model.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/moe/test_xing4_0_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53906 - [Fix] xing4_0: Skip out-of-stage mHC weights during pipeline parallel loading

- Link: https://github.com/sgl-project/sglang/pull/53906
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/xing4_0.py`, `test/registered/unit/models/test_xing4_0_weight_loading.py`; associated commits `f13bb0e00f01`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +160/-0, 170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_xing4_0_weight_loading.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: _tiny_config, _pp_group, _mhc_tensors, TestXing4_0PipelineWeightLoading, touching `_tiny_config, _pp_group, _mhc_tensors`; `python/sglang/srt/models/xing4_0.py` modified +6/-0 (6 lines); hunks: -763,8 +763,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `test/registered/unit/models/test_xing4_0_weight_loading.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: _tiny_config, _pp_group, _mhc_tensors, TestXing4_0PipelineWeightLoading
  - `python/sglang/srt/models/xing4_0.py` modified +6/-0 (6 lines); hunks: -763,8 +763,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_xing4_0_weight_loading.py` added +154/-0
  - runtime: `python/sglang/srt/models/xing4_0.py` modified +6/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_xing4_0_weight_loading.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53620 - [CI] xing4_0: Move test_xing4_0_model from base-b to nightly

- Link: https://github.com/sgl-project/sglang/pull/53620
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/moe/test_xing4_0_model.py`; associated commits `29e515d875b2`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +4/-3, 30 patch lines available.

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

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
