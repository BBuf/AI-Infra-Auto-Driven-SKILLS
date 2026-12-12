# TensorRT-LLM Laguna Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tensorrt_llm/_torch/configs/laguna.py` | [#13559](https://github.com/NVIDIA/TensorRT-LLM/pull/13559) |
| `tensorrt_llm/_torch/models/modeling_laguna.py` | [#13559](https://github.com/NVIDIA/TensorRT-LLM/pull/13559), [#14580](https://github.com/NVIDIA/TensorRT-LLM/pull/14580), [#15110](https://github.com/NVIDIA/TensorRT-LLM/pull/15110), [#15666](https://github.com/NVIDIA/TensorRT-LLM/pull/15666), [#16379](https://github.com/NVIDIA/TensorRT-LLM/pull/16379), [#17532](https://github.com/NVIDIA/TensorRT-LLM/pull/17532), [#17918](https://github.com/NVIDIA/TensorRT-LLM/pull/17918), [#17952](https://github.com/NVIDIA/TensorRT-LLM/pull/17952), [#17968](https://github.com/NVIDIA/TensorRT-LLM/pull/17968), [#18018](https://github.com/NVIDIA/TensorRT-LLM/pull/18018), [#20694](https://github.com/NVIDIA/TensorRT-LLM/pull/20694), [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703), ... (14 total) |
| `tests/unittest/_torch/models/checkpoints/laguna/__init__.py` | [#17290](https://github.com/NVIDIA/TensorRT-LLM/pull/17290) |
| `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` | [#15368](https://github.com/NVIDIA/TensorRT-LLM/pull/15368), [#17290](https://github.com/NVIDIA/TensorRT-LLM/pull/17290), [#17532](https://github.com/NVIDIA/TensorRT-LLM/pull/17532), [#17952](https://github.com/NVIDIA/TensorRT-LLM/pull/17952), [#18018](https://github.com/NVIDIA/TensorRT-LLM/pull/18018) |

## PR Coverage Summary

- Git timeline checked through [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8) on 2026-12-12
- Git-traced PRs: 16
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 16
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-05-21 | [#13559](https://github.com/NVIDIA/TensorRT-LLM/pull/13559) | merged | [None][feat] Add Laguna model support (Poolside Laguna-XS.2) | `tensorrt_llm/_torch/models/modeling_laguna.py`, `tensorrt_llm/_torch/configs/laguna.py` |
| 2026-05-26 | [#14580](https://github.com/NVIDIA/TensorRT-LLM/pull/14580) | merged | [https://nvbugs/6211185][fix] Fix failed GSM8K accuracy tests for LagunaXS on B200/GB200/B300 | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-06-09 | [#15110](https://github.com/NVIDIA/TensorRT-LLM/pull/15110) | merged | [None][feat] Support partial RoPE fusion for Hopper kernels in XQA for Laguna | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-07-03 | [#15368](https://github.com/NVIDIA/TensorRT-LLM/pull/15368) | merged | [None][infra] Improve unit test CI coverage | `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` |
| 2026-07-14 | [#15666](https://github.com/NVIDIA/TensorRT-LLM/pull/15666) | merged | [None][feat] Add Laguna DFlash drafter support | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-08-05 | [#17290](https://github.com/NVIDIA/TensorRT-LLM/pull/17290) | merged | [TRTLLM-13696][test] Part2.2: Migrate CPU only tests - generic, models, disagg | `tests/unittest/_torch/models/checkpoints/laguna/__init__.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`, `tests/unittest/_torch/models/checkpoints/mistral/__init__.py` |
| 2026-08-07 | [#16379](https://github.com/NVIDIA/TensorRT-LLM/pull/16379) | merged | [None][fix] laguna: honour attention_factor as final YaRN scaling coefficient | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-08-16 | [#17532](https://github.com/NVIDIA/TensorRT-LLM/pull/17532) | merged | [TRTLLM-14956][refactor] make MoE implementation selection reproducible | `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` |
| 2026-08-25 | [#18018](https://github.com/NVIDIA/TensorRT-LLM/pull/18018) | merged | [TRTLLM-14958][refactor] separate MoE execution units from complete layers | `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-08-27 | [#17918](https://github.com/NVIDIA/TensorRT-LLM/pull/17918) | merged | [None][feat] laguna: config-driven sqrt-softplus router scoring | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-08-30 | [#17952](https://github.com/NVIDIA/TensorRT-LLM/pull/17952) | merged | [TRTLLM-14843][chore] Establish _torch/moe/ and relocate MoE modules, custom ops, and communication | `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` |
| 2026-09-05 | [#17968](https://github.com/NVIDIA/TensorRT-LLM/pull/17968) | merged | [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-10-23 | [#20741](https://github.com/NVIDIA/TensorRT-LLM/pull/20741) | merged | [TRTLLM-14960][refactor] Give the CUTLASS MoE implementations canonical identities | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-10-28 | [#20694](https://github.com/NVIDIA/TensorRT-LLM/pull/20694) | merged | [None][fix] Load compressed-tensors NVFP4 weights in MiniMax-M3 | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-11-06 | [#20703](https://github.com/NVIDIA/TensorRT-LLM/pull/20703) | merged | [TRTLLM-16725][refactor] BREAKING: Use a string enum for checkpoint formats and simplify checkpoint I/O helpers | `tensorrt_llm/_torch/models/modeling_laguna.py` |
| 2026-12-09 | [#22635](https://github.com/NVIDIA/TensorRT-LLM/pull/22635) | merged | [TRTLLM-18000][feat] Accept precomputed prompt_embeds on the PyTorch backend | `tensorrt_llm/_torch/models/modeling_laguna.py` |

## Per-PR Diff Audit Cards

### PR #13559 - [None][feat] Add Laguna model support (Poolside Laguna-XS.2)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/13559
- Status/date: merged / 2026-05-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/laguna.py`, `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `1921ef17426f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +2013/-28, 2245 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` added +683/-0 (683 lines); hunks: -0,0 +1,683; symbols: LagunaGate, __init__, forward, load_weights, touching `LagunaGate, __init__, forward`; `tensorrt_llm/_torch/configs/laguna.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: LagunaConfig, touching `LagunaConfig`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` added +683/-0 (683 lines); hunks: -0,0 +1,683; symbols: LagunaGate, __init__, forward, load_weights
  - `tensorrt_llm/_torch/configs/laguna.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: LagunaConfig
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -0,0 +1,683 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/configs/laguna.py
@@ -0,0 +1,23 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` added +683/-0; `tensorrt_llm/_torch/configs/laguna.py` added +23/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`, `tensorrt_llm/_torch/configs/laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14580 - [https://nvbugs/6211185][fix] Fix failed GSM8K accuracy tests for LagunaXS on B200/GB200/B300

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14580
- Status/date: merged / 2026-05-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `92e601cd7695`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +9/-4, 48 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-1 (9 lines); hunks: -21,6 +21,7; -247,6 +248,12 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-1 (9 lines); hunks: -21,6 +21,7; -247,6 +248,12 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -21,6 +21,7 @@
+from tensorrt_llm._utils import get_sm_version
@@ -247,6 +248,12 @@ def __init__(
+        # Temporary workaround: Hopper fails without unfused RoPE for Laguna
+        # While Blackwell has issues when RoPE is unfused.
+        # This check is to unblock Blackwell on main while we find proper fixes
+        # https://nvbugs/6211185
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15110 - [None][feat] Support partial RoPE fusion for Hopper kernels in XQA for Laguna

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15110
- Status/date: merged / 2026-06-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `3ddef660355b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +312/-104, 810 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +0/-8 (8 lines); hunks: -21,7 +21,6; -248,12 +247,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +0/-8 (8 lines); hunks: -21,7 +21,6; -248,12 +247,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -21,7 +21,6 @@
-from tensorrt_llm._utils import get_sm_version
@@ -248,12 +247,6 @@ def __init__(
-        # Temporary workaround: Hopper fails without unfused RoPE for Laguna
-        # While Blackwell has issues when RoPE is unfused.
-        # This check is to unblock Blackwell on main while we find proper fixes
-        # https://nvbugs/6211185
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +0/-8
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15368 - [None][infra] Improve unit test CI coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15368
- Status/date: merged / 2026-07-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`; associated commits `fb0d68be9c8f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +127/-54, 802 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` renamed +0/-0 (0 lines).
- Code diff details:
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` renamed +0/-0 (0 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` renamed +0/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15666 - [None][feat] Add Laguna DFlash drafter support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15666
- Status/date: merged / 2026-07-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `f665e59a7d65`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +324/-16, 519 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +5/-0 (5 lines); hunks: -680,3 +680,8 @@ def handle_special_instance_module(; symbols: handle_special_instance_module, DFlashLagunaHfWeightMapper, touching `handle_special_instance_module, DFlashLagunaHfWeightMapper`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +5/-0 (5 lines); hunks: -680,3 +680,8 @@ def handle_special_instance_module(; symbols: handle_special_instance_module, DFlashLagunaHfWeightMapper
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -680,3 +680,8 @@ def handle_special_instance_module(
+@register_mapper("HF", "DFlashLagunaForCausalLM")
+class DFlashLagunaHfWeightMapper(LagunaHfWeightMapper):
+    """The DFlash drafter is a Laguna model; reuse Laguna's weight mapper."""
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17290 - [TRTLLM-13696][test] Part2.2: Migrate CPU only tests - generic, models, disagg

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17290
- Status/date: merged / 2026-08-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/models/checkpoints/laguna/__init__.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`; associated commits `a6aeaff46c19`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 84 files, +335/-62, 1832 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/checkpoints/laguna/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2; `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-0 (2 lines); hunks: -22,6 +22,8; symbols: _FakeQuantMode, __init__, touching `_FakeQuantMode, __init__`; `tests/unittest/_torch/models/checkpoints/mistral/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2.
- Code diff details:
  - `tests/unittest/_torch/models/checkpoints/laguna/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-0 (2 lines); hunks: -22,6 +22,8; symbols: _FakeQuantMode, __init__
  - `tests/unittest/_torch/models/checkpoints/mistral/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/checkpoints/laguna/__init__.py
@@ -0,0 +1,2 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
diff -- tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py
@@ -22,6 +22,8 @@
+pytestmark = pytest.mark.cpu_only
diff -- tests/unittest/_torch/models/checkpoints/mistral/__init__.py
@@ -0,0 +1,2 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/__init__.py` added +2/-0; `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-0; `tests/unittest/_torch/models/checkpoints/mistral/__init__.py` added +2/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/checkpoints/laguna/__init__.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`, `tests/unittest/_torch/models/checkpoints/mistral/__init__.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16379 - [None][fix] laguna: honour attention_factor as final YaRN scaling coefficient

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16379
- Status/date: merged / 2026-08-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `57287cec8ccc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-1, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +9/-1 (10 lines); hunks: -14,6 +14,7; -304,7 +305,14 @@ def _build_rope_from_flat_dict(config, rp_dict: dict) -> Ro...; symbols: _build_rope_from_flat_dict, touching `_build_rope_from_flat_dict`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +9/-1 (10 lines); hunks: -14,6 +14,7; -304,7 +305,14 @@ def _build_rope_from_flat_dict(config, rp_dict: dict) -> Ro...; symbols: _build_rope_from_flat_dict
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -14,6 +14,7 @@
+import math
@@ -304,7 +305,14 @@ def _build_rope_from_flat_dict(config, rp_dict: dict) -> RopeParams:
-                rp.mscale = float(attention_factor)
+                attention_factor = float(attention_factor)
+                # attention_factor is the FINAL YaRN scaling (HF semantics).
+                # create_sinusoidal_positions_yarn applies get_mscale(factor, rp.mscale)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +9/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17532 - [TRTLLM-14956][refactor] make MoE implementation selection reproducible

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17532
- Status/date: merged / 2026-08-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`; associated commits `f75a75b179f2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +2517/-1546, 5316 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +15/-2 (17 lines); hunks: -34,7 +34,12; -127,7 +132,15 @@ def __init__(self, model_config, layer_idx, aux_stream_dict):; symbols: __init__, touching `__init__`; `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +3/-2 (5 lines); hunks: -20,6 +20,7; -39,8 +40,8 @@ def has_fp8_block_scales(self):; symbols: has_fp8_block_scales, _FakeMoE, can_implement, __init__, touching `has_fp8_block_scales, _FakeMoE, can_implement`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +15/-2 (17 lines); hunks: -34,7 +34,12; -127,7 +132,15 @@ def __init__(self, model_config, layer_idx, aux_stream_dict):; symbols: __init__
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +3/-2 (5 lines); hunks: -20,6 +20,7; -39,8 +40,8 @@ def has_fp8_block_scales(self):; symbols: has_fp8_block_scales, _FakeMoE, can_implement, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -34,7 +34,12 @@
-from ..modules.fused_moe import MiniMaxM2MoeRoutingMethod, create_moe, get_moe_cls
+from ..modules.fused_moe import (
+    MiniMaxM2MoeRoutingMethod,
+    RoutingMethodType,
+    create_moe,
+    resolve_moe_cls,
diff -- tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py
@@ -20,6 +20,7 @@
+from tensorrt_llm._torch.modules.fused_moe.impl_contract import MoEEligibility
@@ -39,8 +40,8 @@ def has_fp8_block_scales(self):
-    def can_implement(cls, *args, **kwargs):
-        return True, None
+    def can_implement(cls, p, d):
+        return MoEEligibility.ok()
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +15/-2
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18018 - [TRTLLM-14958][refactor] separate MoE execution units from complete layers

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18018
- Status/date: merged / 2026-08-25
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`; associated commits `244c6ea70afb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +605/-304, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +39/-8 (47 lines); hunks: -14,14 +14,20; -38,21 +44,46 @@ def has_fp8_block_scales(self):; symbols: has_fp8_block_scales, _FakeMoE, can_implement, touching `has_fp8_block_scales, _FakeMoE, can_implement`; `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-7 (15 lines); hunks: -15,7 +15,7; -36,12 +36,13; symbols: __init__, _invert_global_scale, is_special_instance_module, handle_special_instance_module, touching `__init__, _invert_global_scale, is_special_instance_module`.
- Code diff details:
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +39/-8 (47 lines); hunks: -14,14 +14,20; -38,21 +44,46 @@ def has_fp8_block_scales(self):; symbols: has_fp8_block_scales, _FakeMoE, can_implement
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-7 (15 lines); hunks: -15,7 +15,7; -36,12 +36,13; symbols: __init__, _invert_global_scale, is_special_instance_module, handle_special_instance_module
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py
@@ -14,14 +14,20 @@
+from typing import Optional
-from tensorrt_llm._torch.modules.fused_moe.impl_contract import MoEEligibility
-from tensorrt_llm._torch.modules.fused_moe.interface import MoE
+from tensorrt_llm._torch.modules.fused_moe.impl_base import MoEImplBase
+from tensorrt_llm._torch.modules.fused_moe.impl_contract import (
+    MoEDeployment,
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -15,7 +15,7 @@
-from typing import Dict, List, Optional, Type
+from typing import Dict, List, Optional
@@ -36,12 +36,13 @@
+    MoEImplClass,
-from ..modules.fused_moe.interface import MoE, MoEWeightLoadingMode
-from ..modules.fused_moe.interface import MoE as MoEInterface
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +39/-8
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +8/-7
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17918 - [None][feat] laguna: config-driven sqrt-softplus router scoring

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17918
- Status/date: merged / 2026-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `c110d1dc2b19`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +44/-4, 108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +17/-2 (19 lines); hunks: -38,6 +38,7; -59,7 +60,8; symbols: LagunaGate, __init__, load_weights, routing_method, touching `LagunaGate, __init__, load_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +17/-2 (19 lines); hunks: -38,6 +38,7; -59,7 +60,8; symbols: LagunaGate, __init__, load_weights, routing_method
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -38,6 +38,7 @@
+    SqrtSoftplusMoeRoutingMethod,
@@ -59,7 +60,8 @@
-    """Sigmoid router with e_score_correction_bias (MiniMaxM2 routing)."""
+    """Router with e_score_correction_bias and config-driven scoring: "sigmoid"
+    (MiniMaxM2 routing) or "sqrtsoftplus" (DeepSeek-V4-style sqrt-softplus)."""
@@ -68,10 +70,17 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +17/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17952 - [TRTLLM-14843][chore] Establish _torch/moe/ and relocate MoE modules, custom ops, and communication

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17952
- Status/date: merged / 2026-08-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`, `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`; associated commits `c5c985c4a15d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 198 files, +870/-848, 4282 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +7/-7 (14 lines); hunks: -34,20 +34,20; `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-2 (4 lines); hunks: -21,8 +21,8.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +7/-7 (14 lines); hunks: -34,20 +34,20
  - `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-2 (4 lines); hunks: -21,8 +21,8
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -34,20 +34,20 @@
-from ..modules.fused_moe import (
+from ..modules.gated_mlp import GatedMLP
+from ..modules.linear import Linear, TensorParallelMode
+from ..modules.qk_norm_attention import QKNormRoPEAttention
+from ..modules.rms_norm import RMSNorm
+from ..moe.fused_moe import (
diff -- tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py
@@ -21,8 +21,8 @@
-from tensorrt_llm._torch.modules.fused_moe.impl_base import MoEImplBase
-from tensorrt_llm._torch.modules.fused_moe.impl_contract import (
+from tensorrt_llm._torch.moe.fused_moe.impl_base import MoEImplBase
+from tensorrt_llm._torch.moe.fused_moe.impl_contract import (
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +7/-7
  - tests: `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/checkpoints/laguna/test_laguna_weight_mapper.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17968 - [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17968
- Status/date: merged / 2026-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `a56ec2039670`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 336 files, +1079/-925, 5855 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +4/-4 (8 lines); hunks: -24,19 +24,19.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +4/-4 (8 lines); hunks: -24,19 +24,19
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -24,19 +24,19 @@
-from ..attention_backend import AttentionMetadata
-from ..attention_backend.interface import (
+from ..attention.attention import _helix_cp_allgather_input, _helix_cp_output_projection
+from ..attention.backends import AttentionMetadata
+from ..attention.backends.interface import (
+from ..attention.qk_norm_attention import QKNormRoPEAttention
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20741 - [TRTLLM-14960][refactor] Give the CUTLASS MoE implementations canonical identities

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20741
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `9f445c2a865f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 75 files, +5052/-2890, 10144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +12/-1 (13 lines); hunks: -52,7 +52,12; -142,19 +147,24 @@ def __init__(self, model_config, layer_idx, aux_stream_dict):; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +12/-1 (13 lines); hunks: -52,7 +52,12; -142,19 +147,24 @@ def __init__(self, model_config, layer_idx, aux_stream_dict):; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -52,7 +52,12 @@
-from .modeling_utils import DecoderModel, register_auto_model, register_mapper
+from .modeling_utils import (
+    DecoderModel,
+    moe_experts_quant_config,
+    register_auto_model,
+    register_mapper,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +12/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20694 - [None][fix] Load compressed-tensors NVFP4 weights in MiniMax-M3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20694
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `1f9b707232c1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +294/-56, 428 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-53 (55 lines); hunks: -50,7 +50,7; -637,59 +637,8 @@ def preprocess_weights(self, weights: dict) -> dict:; symbols: preprocess_weights, _invert_global_scale, touching `preprocess_weights, _invert_global_scale`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-53 (55 lines); hunks: -50,7 +50,7; -637,59 +637,8 @@ def preprocess_weights(self, weights: dict) -> dict:; symbols: preprocess_weights, _invert_global_scale
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -50,7 +50,7 @@
-from .checkpoints.hf.weight_mapper import HfWeightMapper
+from .checkpoints.hf.weight_mapper import HfWeightMapper, convert_compressed_tensors_nvfp4_weights
@@ -637,59 +637,8 @@ def preprocess_weights(self, weights: dict) -> dict:
-        # Translate llm-compressor "compressed-tensors" NVFP4 naming into what
-        # TRT-LLM's NVFP4 linear / MoE loaders expect. llm-compressor stores
-        #   weight_packed        (uint8, packed FP4)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-53
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20703 - [TRTLLM-16725][refactor] BREAKING: Use a string enum for checkpoint formats and simplify checkpoint I/O helpers

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20703
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `14365676e684`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +408/-181, 1649 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +3/-2 (5 lines); hunks: -22,6 +22,7; -627,7 +628,7 @@ def load_weights(; symbols: load_weights, LagunaHfWeightMapper, preprocess_weights, handle_special_instance_module, touching `load_weights, LagunaHfWeightMapper, preprocess_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +3/-2 (5 lines); hunks: -22,6 +22,7; -627,7 +628,7 @@ def load_weights(; symbols: load_weights, LagunaHfWeightMapper, preprocess_weights, handle_special_instance_module
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -22,6 +22,7 @@
+from tensorrt_llm.checkpoint_format import CheckpointFormat
@@ -627,7 +628,7 @@ def load_weights(
-@register_mapper("HF", "LagunaForCausalLM")
+@register_mapper(CheckpointFormat.HF, "LagunaForCausalLM")
@@ -679,6 +680,6 @@ def handle_special_instance_module(
-@register_mapper("HF", "DFlashLagunaForCausalLM")
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22635 - [TRTLLM-18000][feat] Accept precomputed prompt_embeds on the PyTorch backend

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22635
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_laguna.py`; associated commits `e64b2cf2ce54`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +3671/-114, 5051 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-0 (2 lines); hunks: -602,6 +602,8 @@ def forward(; symbols: forward, LagunaForCausalLM, __init__, touching `forward, LagunaForCausalLM, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-0 (2 lines); hunks: -602,6 +602,8 @@ def forward(; symbols: forward, LagunaForCausalLM, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_laguna.py
@@ -602,6 +602,8 @@ def forward(
+    supports_prompt_embeds = True
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_laguna.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_laguna.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
