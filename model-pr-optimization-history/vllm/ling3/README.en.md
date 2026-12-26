# vLLM Ling 3.0 (BailingMoeV3) Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/inclusionAI/Ling-3.0-flash-VL.yaml` | no retained PR matched this path |
| `recipes/models/inclusionAI/Ling-3.0-flash.yaml` | no retained PR matched this path |
| `recipes/models/inclusionAI/Ling-3.0-tiny.yaml` | no retained PR matched this path |
| `recipes/models/inclusionAI/Ling-3.1-flash.yaml` | no retained PR matched this path |
| `recipes/models/inclusionAI/Ling-3.3-flash.yaml` | [#77850](https://github.com/vllm-project/vllm/pull/77850) |
| `tests/models/multimodal/generation/test_bailing_moe_v3_vl.py` | no retained PR matched this path |
| `tests/models/multimodal/processing/test_bailing_moe_v3_vl.py` | no retained PR matched this path |
| `tests/parser/engine/test_ling3.py` | [#51045](https://github.com/vllm-project/vllm/pull/51045) |
| `tests/transformers_utils/test_bailing_moe_v3_vl_config.py` | [#77379](https://github.com/vllm-project/vllm/pull/77379) |
| `vllm/parser/ling3.py` | [#51045](https://github.com/vllm-project/vllm/pull/51045) |
| `vllm/reasoning/ling3_reasoning_parser.py` | [#51045](https://github.com/vllm-project/vllm/pull/51045) |
| `vllm/tool_parsers/ling3_tool_parser.py` | [#51045](https://github.com/vllm-project/vllm/pull/51045) |
| `vllm/transformers_utils/configs/bailing_moe_v3_vl.py` | [#77379](https://github.com/vllm-project/vllm/pull/77379) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 3
- Extra PRs preserved from existing docs: 4
- Total PRs in this document: 7
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-08-05 | [#51045](https://github.com/vllm-project/vllm/pull/51045) | merged | [Model][Frontend] Add Ling 3.0 Flash BF16, MTP, and parser support | `vllm/model_executor/models/bailing_moe_v3.py`, `vllm/model_executor/models/bailing_moe_v3_mtp.py`, `vllm/tool_parsers/ling3_tool_parser.py` |
| 2026-08-10 | [#51265](https://github.com/vllm-project/vllm/pull/51265) | merged | `[Model][Quantization] Add Ling-3.0-flash-fp8 support` | `vllm/model_executor/models/bailing_moe_v3.py`, `vllm/model_executor/models/bailing_moe_v3_mtp.py` |
| 2026-08-25 | [#53593](https://github.com/vllm-project/vllm/pull/53593) | merged | [Bugfix] BailingMoeV3 KDA: skip absent metadata during CUDA graph profiling | `vllm/model_executor/models/bailing_moe_v3.py` |
| 2026-10-14 | [#61642](https://github.com/vllm-project/vllm/pull/61642) | merged | [Bugfix] Fix TP loading of small block-FP8 MLA gates in BailingMoeV3 | `vllm/model_executor/models/bailing_moe_v3.py` |
| 2026-11-05 | [#65088](https://github.com/vllm-project/vllm/pull/65088) | merged | [Bugfix][Model] Fix Ling3 SwiGLU clamping | `vllm/model_executor/models/bailing_moe_v3.py` |
| 2026-12-25 | [#77379](https://github.com/vllm-project/vllm/pull/77379) | merged | [Model] Add Ling 3.3 Flash CSA and MLA DSpark support | `vllm/transformers_utils/configs/bailing_moe_v3_vl.py`, `tests/transformers_utils/test_bailing_moe_v3_vl_config.py` |
| 2026-12-25 | [#77850](https://github.com/vllm-project/vllm/pull/77850) | merged | [Recipe] Add Ling-3.3-flash | `recipes/models/inclusionAI/Ling-3.3-flash.yaml` |

## Per-PR Diff Audit Cards

### PR #51045 - [Model][Frontend] Add Ling 3.0 Flash BF16, MTP, and parser support

- Link: https://github.com/vllm-project/vllm/pull/51045
- Status/date: merged / 2026-08-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_ling3.py`, `vllm/model_executor/models/bailing_moe_v3.py`, `vllm/model_executor/models/bailing_moe_v3_mtp.py`, `vllm/parser/ling3.py`, `vllm/reasoning/ling3_reasoning_parser.py` and 6 files; associated commits `d4da0c55af3a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +2070/-1, 2176 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/bailing_moe_v3.py` added +1289/-0 (1289 lines); hunks: -0,0 +1,1289; symbols: bailing_v3_kda_attention, bailing_v3_kda_attention_fake, _is_kda_layer, _get_kda_state_shape_for_config, touching `bailing_v3_kda_attention, bailing_v3_kda_attention_fake, _is_kda_layer`; `vllm/model_executor/models/bailing_moe_v3_mtp.py` added +389/-0 (389 lines); hunks: -0,0 +1,389; symbols: _get_draft_hf_config, BailingMoeV3MTPSharedHead, __init__, forward, touching `_get_draft_hf_config, BailingMoeV3MTPSharedHead, __init__`; `vllm/tool_parsers/ling3_tool_parser.py` added +11/-0 (11 lines); hunks: -0,0 +1,11; symbols: Ling3ToolParser, touching `Ling3ToolParser`; `vllm/reasoning/ling3_reasoning_parser.py` added +6/-0 (6 lines); hunks: -0,0 +1,6.
- Code diff details:
  - `vllm/model_executor/models/bailing_moe_v3.py` added +1289/-0 (1289 lines); hunks: -0,0 +1,1289; symbols: bailing_v3_kda_attention, bailing_v3_kda_attention_fake, _is_kda_layer, _get_kda_state_shape_for_config
  - `vllm/model_executor/models/bailing_moe_v3_mtp.py` added +389/-0 (389 lines); hunks: -0,0 +1,389; symbols: _get_draft_hf_config, BailingMoeV3MTPSharedHead, __init__, forward
  - `vllm/tool_parsers/ling3_tool_parser.py` added +11/-0 (11 lines); hunks: -0,0 +1,11; symbols: Ling3ToolParser
  - `vllm/reasoning/ling3_reasoning_parser.py` added +6/-0 (6 lines); hunks: -0,0 +1,6
  - `tests/parser/engine/test_ling3.py` added +105/-0 (105 lines); hunks: -0,0 +1,105; symbols: _tokenizer, test_ling3_registered, test_ling3_defaults_thinking_on, test_ling3_disable_thinking_keeps_reasoning_as_content
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/bailing_moe_v3.py
@@ -0,0 +1,1289 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""vLLM implementation for BailingMoeV3ForCausalLM.
+The HuggingFace reference model mixes MLA full-attention layers with Kimi
+Delta Attention linear layers and Bailing MoE blocks.  This file keeps the V3
+module/weight names aligned with the reference implementation while reusing
diff -- vllm/model_executor/models/bailing_moe_v3_mtp.py
@@ -0,0 +1,389 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Bailing MoE v3 MTP model."""
+from collections.abc import Iterable
+import torch
+import torch.nn as nn
diff -- vllm/tool_parsers/ling3_tool_parser.py
@@ -0,0 +1,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/bailing_moe_v3.py` added +1289/-0; `vllm/model_executor/models/bailing_moe_v3_mtp.py` added +389/-0; `vllm/tool_parsers/ling3_tool_parser.py` added +11/-0; `vllm/reasoning/ling3_reasoning_parser.py` added +6/-0; `vllm/parser/ling3.py` added +83/-0
  - tests: `tests/parser/engine/test_ling3.py` added +105/-0
- Risk and verification: The diff ships test coverage in `tests/models/registry.py`, `tests/parser/engine/test_ling3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51265 - `[Model][Quantization] Add Ling-3.0-flash-fp8 support`

- Link: https://github.com/vllm-project/vllm/pull/51265
- Status/date: merged / 2026-08-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/bailing_moe_v3.py`, `vllm/model_executor/models/bailing_moe_v3_mtp.py`; associated commits `ba1cdcfcf05f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +298/-36, 572 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/bailing_moe_v3.py` modified +224/-21 (245 lines); hunks: -10,6 +10,8; -55,6 +57,8; symbols: bailing_v3_kda_attention, _load_a_log, _is_block_fp8_config, _configure_ling_fp8_quant_config, touching `bailing_v3_kda_attention, _load_a_log, _is_block_fp8_config`; `vllm/model_executor/models/bailing_moe_v3_mtp.py` modified +23/-2 (25 lines); hunks: -15,6 +15,7; -25,8 +26,11; symbols: __init__, compute_logits, BailingMoeV3MTPModel, get_expert_mapping, touching `__init__, compute_logits, BailingMoeV3MTPModel`.
- Code diff details:
  - `vllm/model_executor/models/bailing_moe_v3.py` modified +224/-21 (245 lines); hunks: -10,6 +10,8; -55,6 +57,8; symbols: bailing_v3_kda_attention, _load_a_log, _is_block_fp8_config, _configure_ling_fp8_quant_config
  - `vllm/model_executor/models/bailing_moe_v3_mtp.py` modified +23/-2 (25 lines); hunks: -15,6 +15,7; -25,8 +26,11; symbols: __init__, compute_logits, BailingMoeV3MTPModel, get_expert_mapping
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/bailing_moe_v3.py
@@ -10,6 +10,8 @@
+from math import lcm
+from typing import TypeGuard
@@ -55,6 +57,8 @@
+from vllm.model_executor.layers.quantization.fp8 import Fp8Config
+from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
@@ -79,7 +83,13 @@
diff -- vllm/model_executor/models/bailing_moe_v3_mtp.py
@@ -15,6 +15,7 @@
+from vllm.model_executor.layers.linear import ReplicatedLinear
@@ -25,8 +26,11 @@
+    BailingMoeV3ForCausalLM,
+    _configure_ling_fp8_quant_config,
+    _maybe_pad_block_fp8_shared_expert_checkpoint_tensor,
@@ -79,7 +83,14 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/bailing_moe_v3.py` modified +224/-21; `vllm/model_executor/models/bailing_moe_v3_mtp.py` modified +23/-2
- Risk and verification: The diff ships test coverage in `tests/quantization/test_quark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53593 - [Bugfix] BailingMoeV3 KDA: skip absent metadata during CUDA graph profiling

- Link: https://github.com/vllm-project/vllm/pull/53593
- Status/date: merged / 2026-08-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/bailing_moe_v3.py`; associated commits `09fddeb4ce7e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-1, 12 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/bailing_moe_v3.py` modified +4/-1 (5 lines); hunks: -813,7 +813,10 @@ def _forward(; symbols: _forward, touching `_forward`.
- Code diff details:
  - `vllm/model_executor/models/bailing_moe_v3.py` modified +4/-1 (5 lines); hunks: -813,7 +813,10 @@ def _forward(; symbols: _forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/bailing_moe_v3.py
@@ -813,7 +813,10 @@ def _forward(
-        attn_metadata = attn_metadata_map[self.prefix]
+        attn_metadata = attn_metadata_map.get(self.prefix)
+        if attn_metadata is None:
+            # Profile/warmup dummy runs skip mamba-family metadata.
+            return
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/bailing_moe_v3.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/bailing_moe_v3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61642 - [Bugfix] Fix TP loading of small block-FP8 MLA gates in BailingMoeV3

- Link: https://github.com/vllm-project/vllm/pull/61642
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/bailing_moe_v3.py`; associated commits `3895a8babee2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +27/-3, 51 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/bailing_moe_v3.py` modified +27/-3 (30 lines); hunks: -538,13 +538,34 @@ def __init__(; -593,9 +614,12 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/bailing_moe_v3.py` modified +27/-3 (30 lines); hunks: -538,13 +538,34 @@ def __init__(; -593,9 +614,12 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/bailing_moe_v3.py
@@ -538,13 +538,34 @@ def __init__(
+        block_size = (
+            quant_config.weight_block_size
+            if _is_block_fp8_config(quant_config)
+            else None
+        )
+        self.replicate_g_proj = (
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/bailing_moe_v3.py` modified +27/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/bailing_moe_v3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65088 - [Bugfix][Model] Fix Ling3 SwiGLU clamping

- Link: https://github.com/vllm-project/vllm/pull/65088
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/bailing_moe_v3.py`; associated commits `1ab4476ac9d1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +6/-3, 30 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/bailing_moe_v3.py` modified +3/-1 (4 lines); hunks: -1203,7 +1203,9 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/bailing_moe_v3.py` modified +3/-1 (4 lines); hunks: -1203,7 +1203,9 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/bailing_moe_v3.py
@@ -1203,7 +1203,9 @@ def __init__(
-            activation="silu",
+            activation=(
+                "swiglustep" if self.expert_swiglu_limit is not None else "silu"
+            ),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/bailing_moe_v3.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/bailing_moe_v3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #77379 - [Model] Add Ling 3.3 Flash CSA and MLA DSpark support

- Link: https://github.com/vllm-project/vllm/pull/77379
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/transformers_utils/test_bailing_moe_v3_vl_config.py`, `vllm/transformers_utils/configs/bailing_moe_v3_vl.py`; associated commits `14ba2347ad3e`
- Generated inventory (not a manual audit): GitHub files API, 20 files, +2452/-56, 2819 patch lines available.

- `vllm/transformers_utils/configs/bailing_moe_v3_vl.py` modified +22/-14 (36 lines); hunks: -34,20 +34,28 @@ def _normalize_mrope_parameters(; -98,7 +106,7 @@ def __init__(; symbols: _normalize_mrope_parameters, _build_layer_types, BailingMoeV3TextConfig, __init__
- `tests/transformers_utils/test_bailing_moe_v3_vl_config.py` modified +19/-0 (19 lines); hunks: -9,6 +9,7; -140,6 +141,18 @@ def test_bailing_v3_vl_config_loads_nested_mrope_section(tm...; symbols: test_bailing_v3_vl_config_loads_nested_mrope_section, test_bailing_v3_legacy_text_checkpoint_without_layer_types, test_bailing_v3_text_config_trailing_and_legacy_layers

```diff
diff -- vllm/transformers_utils/configs/bailing_moe_v3_vl.py
@@ -34,20 +34,28 @@ def _normalize_mrope_parameters(
-    layer_group_size: int,
+    layer_group_size: int | list[int],
-    if layer_group_size <= 0:
-        raise ValueError(
-            f"Bailing V3 VL layer_group_size must be positive, got {layer_group_size}"
-        )
diff -- tests/transformers_utils/test_bailing_moe_v3_vl_config.py
@@ -9,6 +9,7 @@
+from tests.config_utils import create_test_model_config
@@ -140,6 +141,18 @@ def test_bailing_v3_vl_config_loads_nested_mrope_section(tmp_path: Path, field:
+def test_bailing_v3_legacy_text_checkpoint_without_layer_types():
+    config = create_test_model_config(
+        hf_overrides={
+            "architectures": ["BailingMoeV3ForCausalLM"],
```

### PR #77850 - [Recipe] Add Ling-3.3-flash

- Link: https://github.com/vllm-project/vllm/pull/77850
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/inclusionAI/Ling-3.3-flash.yaml`; associated commits `999a4e760afe`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +171/-0, 172 patch lines available.

- `recipes/models/inclusionAI/Ling-3.3-flash.yaml` added +171/-0 (171 lines); hunks: -0,0 +1,171

```diff
diff -- recipes/models/inclusionAI/Ling-3.3-flash.yaml
@@ -0,0 +1,171 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "Ling-3.3-flash"
+  slug: "ling-3-3-flash"
+  provider: "inclusionAI"
+  description: "Ling-3.3-flash vision-language MoE with compressed sparse attention, block-FP8 weights, and optional DSpark speculative decoding"
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
