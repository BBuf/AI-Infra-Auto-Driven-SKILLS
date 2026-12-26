# SGLang IQuest Q1/LoopCoder Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#41818](https://github.com/sgl-project/sglang/pull/41818) |
| `python/sglang/srt/configs/iquest_q1.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590) |
| `python/sglang/srt/function_call/iquest_q1_detector.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#57401](https://github.com/sgl-project/sglang/pull/57401), [#58043](https://github.com/sgl-project/sglang/pull/58043) |
| `python/sglang/srt/models/iquest_loopcoder.py` | [#16348](https://github.com/sgl-project/sglang/pull/16348), [#17784](https://github.com/sgl-project/sglang/pull/17784), [#21135](https://github.com/sgl-project/sglang/pull/21135), [#28567](https://github.com/sgl-project/sglang/pull/28567), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#48758](https://github.com/sgl-project/sglang/pull/48758), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/models/iquest_q1.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#41815](https://github.com/sgl-project/sglang/pull/41815), [#42311](https://github.com/sgl-project/sglang/pull/42311), [#42312](https://github.com/sgl-project/sglang/pull/42312), [#42348](https://github.com/sgl-project/sglang/pull/42348), [#42426](https://github.com/sgl-project/sglang/pull/42426), [#42481](https://github.com/sgl-project/sglang/pull/42481), [#44993](https://github.com/sgl-project/sglang/pull/44993), [#48781](https://github.com/sgl-project/sglang/pull/48781) |
| `python/sglang/srt/models/iquest_q1_mtp.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#48781](https://github.com/sgl-project/sglang/pull/48781) |
| `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#48053](https://github.com/sgl-project/sglang/pull/48053), [#51524](https://github.com/sgl-project/sglang/pull/51524) |
| `test/registered/unit/function_call/test_iquest_q1_detector.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#46481](https://github.com/sgl-project/sglang/pull/46481), [#53957](https://github.com/sgl-project/sglang/pull/53957) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 27
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 27
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-01-12 | [#16348](https://github.com/sgl-project/sglang/pull/16348) | merged | [Model] Support IQuest-Coder-40B-Loop | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-03-18 | [#17784](https://github.com/sgl-project/sglang/pull/17784) | merged | Upgrade transformers==5.3.0 | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-03-26 | [#21135](https://github.com/sgl-project/sglang/pull/21135) | merged | fix: use get_rope_config() to support models without rope_parameters | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-09-03 | [#37210](https://github.com/sgl-project/sglang/pull/37210) | merged | [CI][RFC] Replace black-jupyter with ruff-format | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-09-29 | [#41590](https://github.com/sgl-project/sglang/pull/41590) | merged | [Model] Add IQuest Q1 support and MTP draft | `python/sglang/srt/models/iquest_q1.py`, `test/registered/unit/function_call/test_iquest_q1_detector.py`, `test/registered/unit/models/test_iquest_q1.py` |
| 2026-09-30 | [#41815](https://github.com/sgl-project/sglang/pull/41815) | merged | [Refactor] Stop passing models' layers the placement they already read | `python/sglang/srt/models/iquest_q1.py` |
| 2026-09-30 | [#41818](https://github.com/sgl-project/sglang/pull/41818) | merged | [Feature] Add --attn-dp-size and deprecate --enable-dp-attention | `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` |
| 2026-10-03 | [#42311](https://github.com/sgl-project/sglang/pull/42311) | merged | [Refactor] Build the ZAYA1, IQuest-Q1 and Gemma 4 decoders from stage boundaries | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-03 | [#42312](https://github.com/sgl-project/sglang/pull/42312) | merged | [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-03 | [#42348](https://github.com/sgl-project/sglang/pull/42348) | merged | [Refactor] Let the remaining placement consumers read the parallel context | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-04 | [#42481](https://github.com/sgl-project/sglang/pull/42481) | merged | [Refactor] Build layer stacks in order with append_stages | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-07 | [#42426](https://github.com/sgl-project/sglang/pull/42426) | merged | [Refactor] Let linear layers select their parallel group | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-20 | [#44993](https://github.com/sgl-project/sglang/pull/44993) | merged | [Refactor] moe: Derive layer contracts from the selected quant method | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-26 | [#46481](https://github.com/sgl-project/sglang/pull/46481) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_iquest_q1_detector.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-11-05 | [#48053](https://github.com/sgl-project/sglang/pull/48053) | merged | [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small | `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` |
| 2026-11-06 | [#48758](https://github.com/sgl-project/sglang/pull/48758) | merged | [Refactor] utils: Move domain-dependent modules out of `srt.utils` | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/iquest_loopcoder.py`, `python/sglang/srt/models/iquest_q1.py`, `python/sglang/srt/models/iquest_q1_mtp.py` |
| 2026-11-27 | [#51524](https://github.com/sgl-project/sglang/pull/51524) | merged | [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does | `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_iquest_q1_detector.py` |
| 2026-12-13 | [#57401](https://github.com/sgl-project/sglang/pull/57401) | merged | [Fix] deps: Replace orjson with meteorjson to avoid its unpatched RCE | `python/sglang/srt/function_call/iquest_q1_detector.py` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx`, `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`, `python/sglang/srt/mem_cache/storage/flexkv/README.md` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-12-22 | [#58043](https://github.com/sgl-project/sglang/pull/58043) | merged | [Fix] openai: Preserve integers beyond 64 bits across JSON request and tool-argument parsing | `python/sglang/srt/function_call/iquest_q1_detector.py` |

## Per-PR Diff Audit Cards

### PR #16348 - [Model] Support IQuest-Coder-40B-Loop

- Link: https://github.com/sgl-project/sglang/pull/16348
- Status/date: merged / 2026-01-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_loopcoder.py`; associated commits `7b682de870d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +524/-1, 551 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_loopcoder.py` added +498/-0 (498 lines); hunks: -0,0 +1,498; symbols: LoopGateProjection, __init__, forward, LoopCoderAttention, touching `LoopGateProjection, __init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/iquest_loopcoder.py` added +498/-0 (498 lines); hunks: -0,0 +1,498; symbols: LoopGateProjection, __init__, forward, LoopCoderAttention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -0,0 +1,498 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` added +498/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17784 - Upgrade transformers==5.3.0

- Link: https://github.com/sgl-project/sglang/pull/17784
- Status/date: merged / 2026-03-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_loopcoder.py`; associated commits `d1e95af28206`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +1136/-343, 2752 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -166,8 +166,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -166,8 +166,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -166,8 +166,8 @@ def __init__(
-        rope_theta = getattr(config, "rope_theta", 10000)
-        rope_scaling = getattr(config, "rope_scaling", None)
+        rope_theta = config.rope_parameters["rope_theta"]
+        rope_scaling = config.rope_parameters
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21135 - fix: use get_rope_config() to support models without rope_parameters

- Link: https://github.com/sgl-project/sglang/pull/21135
- Status/date: merged / 2026-03-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_loopcoder.py`; associated commits `646573e4e8d1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +44/-42, 342 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -39,6 +39,7; -166,8 +167,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -39,6 +39,7; -166,8 +167,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -39,6 +39,7 @@
+from sglang.srt.utils.hf_transformers_utils import get_rope_config
@@ -166,8 +167,7 @@ def __init__(
-        rope_theta = config.rope_parameters["rope_theta"]
-        rope_scaling = config.rope_parameters
+        rope_theta, rope_scaling = get_rope_config(config)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- Link: https://github.com/sgl-project/sglang/pull/28567
- Status/date: merged / 2026-06-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_loopcoder.py`; associated commits `53318911cab4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 184 files, +1865/-1727, 8932 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -20,7 +20,6; -38,6 +37,7; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -20,7 +20,6; -38,6 +37,7; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -20,7 +20,6 @@
-from sglang.srt.distributed import get_tensor_model_parallel_world_size
@@ -38,6 +37,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -64,7 +64,7 @@ def __init__(
-        tp_size = get_tensor_model_parallel_world_size()
+        tp_size = get_parallel().tp_size
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- Link: https://github.com/sgl-project/sglang/pull/37210
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_loopcoder.py`; associated commits `28262c20df6f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1411 files, +7767/-8177, 38144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -90,9 +90,9 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -90,9 +90,9 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -90,9 +90,9 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:
-        assert (
-            num_heads == self.num_heads
-        ), f"Expected {self.num_heads} heads, got {num_heads}"
+        assert num_heads == self.num_heads, (
+            f"Expected {self.num_heads} heads, got {num_heads}"
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41590 - [Model] Add IQuest Q1 support and MTP draft

- Link: https://github.com/sgl-project/sglang/pull/41590
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`, `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx`, `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py`, `python/sglang/srt/configs/iquest_q1.py`, `python/sglang/srt/function_call/iquest_q1_detector.py` and 9 files; associated commits `79cafec013d0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +2778/-29, 3214 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_q1.py` added +732/-0 (732 lines); hunks: -0,0 +1,732; symbols: _apply_learned_sink_kernel, _apply_learned_sink, IQuestQ1RMSNorm, __init__, touching `_apply_learned_sink_kernel, _apply_learned_sink, IQuestQ1RMSNorm`; `test/registered/unit/function_call/test_iquest_q1_detector.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: TestIQuestQ1Detector, setUp, test_surrounding_text_is_preserved_in_each_mode, test_non_stream_preserves_unparsed_text_around_valid_calls, touching `TestIQuestQ1Detector, setUp, test_surrounding_text_is_preserved_in_each_mode`; `test/registered/unit/models/test_iquest_q1.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: TestIQuestQ1WeightLoading, test_target_ignores_native_mtp_weights, test_unrecognized_quantized_parameters_warn_but_partial_weights_fail, test_target_fused_loaders_require_every_checkpoint_shard, touching `TestIQuestQ1WeightLoading, test_target_ignores_native_mtp_weights, test_unrecognized_quantized_parameters_warn_but_partial_weights_fail`; `python/sglang/srt/configs/iquest_q1.py` added +217/-0 (217 lines); hunks: -0,0 +1,217; symbols: IQuestQ1Config, __init__, IQuestQ1MTPConfig, touching `IQuestQ1Config, __init__, IQuestQ1MTPConfig`.
- Code diff details:
  - `python/sglang/srt/models/iquest_q1.py` added +732/-0 (732 lines); hunks: -0,0 +1,732; symbols: _apply_learned_sink_kernel, _apply_learned_sink, IQuestQ1RMSNorm, __init__
  - `test/registered/unit/function_call/test_iquest_q1_detector.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: TestIQuestQ1Detector, setUp, test_surrounding_text_is_preserved_in_each_mode, test_non_stream_preserves_unparsed_text_around_valid_calls
  - `test/registered/unit/models/test_iquest_q1.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: TestIQuestQ1WeightLoading, test_target_ignores_native_mtp_weights, test_unrecognized_quantized_parameters_warn_but_partial_weights_fail, test_target_fused_loaders_require_every_checkpoint_shard
  - `python/sglang/srt/configs/iquest_q1.py` added +217/-0 (217 lines); hunks: -0,0 +1,217; symbols: IQuestQ1Config, __init__, IQuestQ1MTPConfig
  - `python/sglang/srt/models/iquest_q1_mtp.py` added +204/-0 (204 lines); hunks: -0,0 +1,204; symbols: IQuestQ1MTPInnerLayer, __init__, forward, IQuestQ1MTPLayer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -0,0 +1,732 @@
+import logging
+from typing import Iterable, Optional, Tuple
+import torch
+import triton
+import triton.language as tl
+from torch import nn
diff -- test/registered/unit/function_call/test_iquest_q1_detector.py
@@ -0,0 +1,245 @@
+import json
+import unittest
+from types import SimpleNamespace
+from sglang.srt.entrypoints.openai.protocol import (
+    Function,
+    Tool,
diff -- test/registered/unit/models/test_iquest_q1.py
@@ -0,0 +1,223 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_q1.py` added +732/-0; `python/sglang/srt/configs/iquest_q1.py` added +217/-0; `python/sglang/srt/models/iquest_q1_mtp.py` added +204/-0; `python/sglang/srt/function_call/iquest_q1_detector.py` added +176/-0
  - tests: `test/registered/unit/function_call/test_iquest_q1_detector.py` added +245/-0; `test/registered/unit/models/test_iquest_q1.py` added +223/-0; `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` added +104/-0
  - docs: `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx` added +80/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_iquest_q1_detector.py`, `test/registered/unit/models/test_iquest_q1.py`, `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41815 - [Refactor] Stop passing models' layers the placement they already read

- Link: https://github.com/sgl-project/sglang/pull/41815
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_q1.py`; associated commits `00659ac0998b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +11/-32, 148 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_q1.py` modified +0/-2 (2 lines); hunks: -294,8 +294,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/iquest_q1.py` modified +0/-2 (2 lines); hunks: -294,8 +294,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -294,8 +294,6 @@ def __init__(
-            kv_tp_rank=attn_tp_rank,
-            kv_tp_size=attn_tp_size,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_q1.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41818 - [Feature] Add --attn-dp-size and deprecate --enable-dp-attention

- Link: https://github.com/sgl-project/sglang/pull/41818
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py`; associated commits `a9c97c9f6973`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 366 files, +1697/-1900, 11488 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` modified +2/-1 (3 lines); hunks: -5,6 +5,7; -33,7 +34,7 @@ def _iquest_q1_overrides(server_args: Any, hf_config: Any) ->...; symbols: _iquest_q1_overrides, touching `_iquest_q1_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` modified +2/-1 (3 lines); hunks: -5,6 +5,7; -33,7 +34,7 @@ def _iquest_q1_overrides(server_args: Any, hf_config: Any) ->...; symbols: _iquest_q1_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/iquest_q1.py
@@ -5,6 +5,7 @@
+from sglang.srt.runtime_context import attn_dp_enabled_of
@@ -33,7 +34,7 @@ def _iquest_q1_overrides(server_args: Any, hf_config: Any) -> dict:
-    if cfg.enable_dp_attention:
+    if attn_dp_enabled_of(cfg):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42311 - [Refactor] Build the ZAYA1, IQuest-Q1 and Gemma 4 decoders from stage boundaries

- Link: https://github.com/sgl-project/sglang/pull/42311
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_q1.py`; associated commits `71b04e02cfd8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +433/-174, 1082 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_q1.py` modified +89/-20 (109 lines); hunks: -9,6 +9,17; -180,8 +191,10 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/iquest_q1.py` modified +89/-20 (109 lines); hunks: -9,6 +9,17; -180,8 +191,10 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -9,6 +9,17 @@
+from sglang.srt.layers.layer_boundary import (
+    declare_attn,
+    declare_ffn,
+    make_stages,
+)
+from sglang.srt.layers.layer_boundary.output import OutputTransform
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +89/-20
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_q1.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42312 - [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use

- Link: https://github.com/sgl-project/sglang/pull/42312
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_q1.py`; associated commits `7be5e3473cdb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 73 files, +290/-429, 1678 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_q1.py` modified +2/-3 (5 lines); hunks: -532,9 +532,8 @@ def forward(; symbols: forward, IQuestQ1Model, touching `forward, IQuestQ1Model`.
- Code diff details:
  - `python/sglang/srt/models/iquest_q1.py` modified +2/-3 (5 lines); hunks: -532,9 +532,8 @@ def forward(; symbols: forward, IQuestQ1Model
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -532,9 +532,8 @@ def forward(
-        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
-            mlp_output = self.mlp(hidden_states)
-        return ffn_exit.finish(mlp_output)
+        mlp_output = self.mlp(hidden_states)
+        return self.ffn_boundary.finish(mlp_output, forward_batch)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_q1.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42348 - [Refactor] Let the remaining placement consumers read the parallel context

- Link: https://github.com/sgl-project/sglang/pull/42348
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_q1.py`; associated commits `10edb05e72af`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 73 files, +875/-362, 2678 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_q1.py` modified +9/-0 (9 lines); hunks: -9,6 +9,7; -313,6 +314,14 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/iquest_q1.py` modified +9/-0 (9 lines); hunks: -9,6 +9,7; -313,6 +314,14 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -9,6 +9,7 @@
+from sglang.srt.layers.dp_attention import reject_attn_tp_shard_with_tp_reduce
@@ -313,6 +314,14 @@ def __init__(
+        # The decoder boundary reduces partial attention outputs. Only a
+        # standalone attention that owns its TP reduction needs this guard.
+        if reduce_results:
+            reject_attn_tp_shard_with_tp_reduce(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +9/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_q1.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42481 - [Refactor] Build layer stacks in order with append_stages

- Link: https://github.com/sgl-project/sglang/pull/42481
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_q1.py`; associated commits `1f299e9f2f34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +1848/-1293, 5539 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_q1.py` modified +2/-8 (10 lines); hunks: -11,9 +11,9; -496,7 +496,7 @@ def __init__(; symbols: __init__, _attn_output, touching `__init__, _attn_output`.
- Code diff details:
  - `python/sglang/srt/models/iquest_q1.py` modified +2/-8 (10 lines); hunks: -11,9 +11,9; -496,7 +496,7 @@ def __init__(; symbols: __init__, _attn_output
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -11,9 +11,9 @@
+    append_stages,
-    make_stages,
@@ -496,7 +496,7 @@ def __init__(
-        self.attn_boundary, self.ffn_boundary = make_stages(
+        self.attn_boundary, self.ffn_boundary = append_stages(
@@ -515,12 +515,6 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +2/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_q1.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42426 - [Refactor] Let linear layers select their parallel group

- Link: https://github.com/sgl-project/sglang/pull/42426
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_q1.py`; associated commits `4c5130ac5ab9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +832/-177, 1816 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_q1.py` modified +2/-4 (6 lines); hunks: -310,8 +310,7 @@ def __init__(; -327,8 +326,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/iquest_q1.py` modified +2/-4 (6 lines); hunks: -310,8 +310,7 @@ def __init__(; -327,8 +326,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -310,8 +310,7 @@ def __init__(
-            tp_rank=attn_tp_rank,
-            tp_size=attn_tp_size,
+            parallel_group="attn_tp",
@@ -327,8 +326,7 @@ def __init__(
-            tp_rank=attn_tp_rank,
-            tp_size=attn_tp_size,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +2/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_q1.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- Link: https://github.com/sgl-project/sglang/pull/44993
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_q1.py`; associated commits `4f8f06faf3ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +2599/-372, 4583 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_q1.py` modified +4/-0 (4 lines); hunks: -222,6 +222,10 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/iquest_q1.py` modified +4/-0 (4 lines); hunks: -222,6 +222,10 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -222,6 +222,10 @@ def __init__(
+        self.topk.bind_runner_backend(
+            self.experts.runner_backend,
+            routing_method_type=self.experts.routing_method_type,
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_q1.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46481 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/46481
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_iquest_q1_detector.py`; associated commits `fb40bdcff3b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1142 files, +1170/-1170, 10330 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestIQuestQ1Detector, touching `TestIQuestQ1Detector`.
- Code diff details:
  - `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestIQuestQ1Detector
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_iquest_q1_detector.py
@@ -13,7 +13,7 @@
-register_cpu_ci(est_time=2, suite="base-a-test-cpu")
+register_cpu_ci(est_time=11, suite="base-a-test-cpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_iquest_q1_detector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- Link: https://github.com/sgl-project/sglang/pull/47990
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_loopcoder.py`; associated commits `5bffd7427425`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 648 files, +1559/-3192, 13111 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7.
- Code diff details:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -39,7 +39,7 @@
-from sglang.srt.utils.hf_transformers_utils import get_rope_config
+from sglang.srt.utils.hf_transformers import get_rope_config
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48053 - [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small

- Link: https://github.com/sgl-project/sglang/pull/48053
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`; associated commits `29e9bbfa856f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 368 files, +387/-379, 3363 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7; symbols: torch_reference, touching `torch_reference`.
- Code diff details:
  - `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7; symbols: torch_reference
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py
@@ -6,7 +6,7 @@
-register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48758 - [Refactor] utils: Move domain-dependent modules out of `srt.utils`

- Link: https://github.com/sgl-project/sglang/pull/48758
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_loopcoder.py`; associated commits `93cfea6b12a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 185 files, +355/-380, 2976 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -20,6 +20,7; -39,7 +40,6.
- Code diff details:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -20,6 +20,7; -39,7 +40,6
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -20,6 +20,7 @@
+from sglang.srt.hf_transformers import get_rope_config
@@ -39,7 +40,6 @@
-from sglang.srt.utils.hf_transformers import get_rope_config
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_loopcoder.py`, `python/sglang/srt/models/iquest_q1.py`, `python/sglang/srt/models/iquest_q1_mtp.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-1 (3 lines); hunks: -31,6 +31,8; -39,7 +41,6; `python/sglang/srt/models/iquest_q1.py` modified +2/-1 (3 lines); hunks: -36,14 +36,15; `python/sglang/srt/models/iquest_q1_mtp.py` modified +1/-1 (2 lines); hunks: -6,6 +6,7; -17,7 +18,6; symbols: IQuestQ1MTPInnerLayer, touching `IQuestQ1MTPInnerLayer`.
- Code diff details:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-1 (3 lines); hunks: -31,6 +31,8; -39,7 +41,6
  - `python/sglang/srt/models/iquest_q1.py` modified +2/-1 (3 lines); hunks: -36,14 +36,15
  - `python/sglang/srt/models/iquest_q1_mtp.py` modified +1/-1 (2 lines); hunks: -6,6 +6,7; -17,7 +18,6; symbols: IQuestQ1MTPInnerLayer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -31,6 +31,8 @@
+from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.layer_list import make_layers
@@ -39,7 +41,6 @@
-from sglang.srt.utils import add_prefix, make_layers
diff -- python/sglang/srt/models/iquest_q1.py
@@ -36,14 +36,15 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
+from sglang.srt.layers.utils.layer_list import make_layers
-from sglang.srt.utils import add_prefix, make_layers, set_weight_attrs
diff -- python/sglang/srt/models/iquest_q1_mtp.py
@@ -6,6 +6,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -17,7 +18,6 @@
-from sglang.srt.utils import add_prefix
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-1; `python/sglang/srt/models/iquest_q1.py` modified +2/-1; `python/sglang/srt/models/iquest_q1_mtp.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/iquest_loopcoder.py`, `python/sglang/srt/models/iquest_q1.py`, `python/sglang/srt/models/iquest_q1_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51524 - [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does

- Link: https://github.com/sgl-project/sglang/pull/51524
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`; associated commits `db8c562023fd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 126 files, +268/-128, 1615 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +2/-1 (3 lines); hunks: -3,10 +3,11; symbols: torch_reference, touching `torch_reference`.
- Code diff details:
  - `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +2/-1 (3 lines); hunks: -3,10 +3,11; symbols: torch_reference
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py
@@ -3,10 +3,11 @@
-from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
+register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7.
- Code diff details:
  - `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53957 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/53957
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_iquest_q1_detector.py`; associated commits `22a8bda2c80b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1259 files, +1284/-1284, 11371 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestIQuestQ1Detector, touching `TestIQuestQ1Detector`.
- Code diff details:
  - `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestIQuestQ1Detector
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_iquest_q1_detector.py
@@ -13,7 +13,7 @@
-register_cpu_ci(est_time=11, suite="base-a-test-cpu")
+register_cpu_ci(est_time=2, suite="base-a-test-cpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_iquest_q1_detector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57401 - [Fix] deps: Replace orjson with meteorjson to avoid its unpatched RCE

- Link: https://github.com/sgl-project/sglang/pull/57401
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/iquest_q1_detector.py`; associated commits `40bb7c23fda8`
- Generated inventory (not a manual audit): GitHub files API, 53 files, +268/-136, 1382 patch lines available.

- `python/sglang/srt/function_call/iquest_q1_detector.py` modified +2/-2 (4 lines); hunks: -1,4 +1,4; -143,7 +143,7 @@ def has_tool_call(self, text):; symbols: has_tool_call, detect_and_parse

```diff
diff -- python/sglang/srt/function_call/iquest_q1_detector.py
@@ -1,4 +1,4 @@
-import orjson
+import meteorjson
@@ -143,7 +143,7 @@ def has_tool_call(self, text):
-        value = orjson.loads(text)
+        value = meteorjson.loads(text)
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

- `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: IQuest-Q1

```diff
diff -- docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx
@@ -3,8 +3,11 @@ title: IQuest-Q1
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- Link: https://github.com/sgl-project/sglang/pull/58324
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`, `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx`; associated commits `7ee124b5277c`
- Generated inventory (not a manual audit): GitHub files API, 57 files, +158/-136, 846 patch lines available.

- `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx` modified +1/-1 (2 lines); hunks: -31,7 +31,7 @@ export const config = {
- `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +1/-1 (2 lines); hunks: -17,7 +17,7 @@ capabilities: [moe, reasoning, tool-calling]
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/src/snippets/configs/IQuestLab/iquest-q1.jsx
@@ -31,7 +31,7 @@ export const config = {
-  dockerImages: { h200: "lmsysorg/sglang:dev" },
+  dockerImages: { h200: "lmsysorg/sglang-nightly:dev" },
diff -- docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx
@@ -17,7 +17,7 @@ capabilities: [moe, reasoning, tool-calling]
-docker pull lmsysorg/sglang:dev
+docker pull lmsysorg/sglang-nightly:dev
diff -- python/sglang/srt/mem_cache/storage/flexkv/README.md
@@ -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.
-* `lmsysorg/sglang:dev` (or any sglang container with CUDA 12.x + torch 2.10+).
+* `lmsysorg/sglang-nightly:dev` (or any sglang container with CUDA 12.x + torch 2.10+).
@@ -32,7 +32,7 @@ docker run -d --name flexkv-sglang \
-  lmsysorg/sglang:dev sleep infinity
+  lmsysorg/sglang-nightly:dev sleep infinity
@@ -104,7 +104,7 @@ docker exec -d flexkv-sglang bash -c '
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- Link: https://github.com/sgl-project/sglang/pull/59086
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/iquest_loopcoder.py`; associated commits `38aa6c343b0e`
- Generated inventory (not a manual audit): GitHub files API, 331 files, +7634/-15000, 36306 patch lines available.

- `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-10 (12 lines); hunks: -29,7 +29,7; -133,15 +133,7 @@ def __init__(; symbols: __init__

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -29,7 +29,7 @@
-from sglang.srt.layers.radix_attention import RadixAttention
+from sglang.srt.layers.radix_attention import RadixAttention, init_tp_attention_heads
@@ -133,15 +133,7 @@ def __init__(
-        self.total_num_heads = num_heads
-        assert self.total_num_heads % tp_size == 0
-        self.num_heads = self.total_num_heads // tp_size
```

### PR #58043 - [Fix] openai: Preserve integers beyond 64 bits across JSON request and tool-argument parsing

- Link: https://github.com/sgl-project/sglang/pull/58043
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/iquest_q1_detector.py`; associated commits `1433bf945d2c`
- Generated inventory (not a manual audit): GitHub files API, 19 files, +201/-86, 761 patch lines available.

- `python/sglang/srt/function_call/iquest_q1_detector.py` modified +2/-3 (5 lines); hunks: -1,5 +1,3; -8,6 +6,7; symbols: IQuestQ1Detector, has_tool_call, detect_and_parse

```diff
diff -- python/sglang/srt/function_call/iquest_q1_detector.py
@@ -1,5 +1,3 @@
-import meteorjson
@@ -8,6 +6,7 @@
+from sglang.srt.utils.json_response import loads_json
@@ -143,7 +142,7 @@ def has_tool_call(self, text):
-        value = meteorjson.loads(text)
+        value = loads_json(text)
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
