# TensorRT-LLM Inkling Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/source/deployment-guide/deployment-guide-for-inkling-2-small-on-trtllm.md` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/_torch/configs/inkling2.py` | [#22625](https://github.com/NVIDIA/TensorRT-LLM/pull/22625) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/config.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/cache.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/weights.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/mxfp8_moe.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/paged_attention.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/short_conv.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/attention/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/attention/inkling2_attention_prologue.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/attention/inkling2_paged_attention.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/conv/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/conv/inkling2_short_conv.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_mxfp8_experts.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_nvfp4_experts.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_router.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/residual/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/residual/inkling2_residual_mix.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/routing.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/llmapi/reasoning/inkling.py` | [#22626](https://github.com/NVIDIA/TensorRT-LLM/pull/22626), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/serve/tool_parser/inkling_tool_parser.py` | [#22626](https://github.com/NVIDIA/TensorRT-LLM/pull/22626), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tests/integration/defs/accuracy/modeling_v2/inkling2/__init__.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tests/integration/defs/accuracy/modeling_v2/inkling2/inkling_2_small_nvfp4__sm_103__tep4/__init__.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tests/integration/defs/accuracy/modeling_v2/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_accuracy.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_cache.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_modeling.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_weights.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/attention/test_modeling_v2_inkling2_attention_prologue.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/attention/test_modeling_v2_inkling2_paged_attention.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/conv/test_modeling_v2_inkling2_short_conv.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/test_modeling_v2_inkling2_moe.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/residual/test_modeling_v2_inkling2_residual_mix.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/test_config.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/test_routing.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py` | [#22626](https://github.com/NVIDIA/TensorRT-LLM/pull/22626), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |

## PR Coverage Summary

- Git timeline checked through [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8) on 2026-12-12
- Git-traced PRs: 5
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 5
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-11-20 | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) | merged | [None][feat] Add the Inkling 2 Modeling V2 family: operators, kernels and the Inkling-2-Small target | `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/weights.py`, `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_weights.py` |
| 2026-11-30 | [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) | merged | [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks | `tests/unittest/_torch/modeling_v2/models/inkling2/ops/conv/test_modeling_v2_inkling2_short_conv.py`, `tensorrt_llm/_torch/pyexecutor/llm_request.py` |
| 2026-12-02 | [#22625](https://github.com/NVIDIA/TensorRT-LLM/pull/22625) | merged | [None][feat] Load Inkling 2 checkpoints for Modeling V2 targets | `tensorrt_llm/_torch/configs/inkling2.py` |
| 2026-12-07 | [#22626](https://github.com/NVIDIA/TensorRT-LLM/pull/22626) | merged | [None][feat] Add Inkling reasoning and tool parsers and a config EOS fallback | `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py`, `tensorrt_llm/llmapi/reasoning/inkling.py`, `tensorrt_llm/serve/tool_parser/inkling_tool_parser.py` |
| 2026-12-11 | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) | merged | [TRTLLM-18080][feat] Serve Inkling-2-Small through the LLM API and trtllm-serve with a GSM8K gate | `tests/unittest/_torch/modeling_v2/models/inkling2/test_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/routing.py`, `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py` |

## Per-PR Diff Audit Cards

### PR #22627 - [None][feat] Add the Inkling 2 Modeling V2 family: operators, kernels and the Inkling-2-Small target

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22627
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/config.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/cache.py` and 32 files; associated commits `5a11bd373e4a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +5077/-1, 5131 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py` added +441/-0 (441 lines); hunks: -0,0 +1,441; symbols: text_config_of, _Step, Inkling2SmallCore, __init__, touching `text_config_of, _Step, Inkling2SmallCore`; `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/weights.py` added +430/-0 (430 lines); hunks: -0,0 +1,430; symbols: Shares, heads, kv_heads, q_width, touching `Shares, heads, kv_heads`; `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_weights.py` added +419/-0 (419 lines); hunks: -0,0 +1,419; symbols: _dims, checkpoint_layout, _mapping, test_every_entry_transforms_to_its_declared_share, touching `_dims, checkpoint_layout, _mapping`; `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/paged_attention.py` added +321/-0 (321 lines); hunks: -0,0 +1,321; symbols: _append_kv_kernel, _attention_kernel, append_kv, tile_plan, touching `_append_kv_kernel, _attention_kernel, append_kv`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py` added +441/-0 (441 lines); hunks: -0,0 +1,441; symbols: text_config_of, _Step, Inkling2SmallCore, __init__
  - `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/weights.py` added +430/-0 (430 lines); hunks: -0,0 +1,430; symbols: Shares, heads, kv_heads, q_width
  - `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_weights.py` added +419/-0 (419 lines); hunks: -0,0 +1,419; symbols: _dims, checkpoint_layout, _mapping, test_every_entry_transforms_to_its_declared_share
  - `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/paged_attention.py` added +321/-0 (321 lines); hunks: -0,0 +1,321; symbols: _append_kv_kernel, _attention_kernel, append_kv, tile_plan
  - `tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/test_modeling_v2_inkling2_moe.py` added +319/-0 (319 lines); hunks: -0,0 +1,319; symbols: _seed, _routing, _rel_rms, _e4m3_scales
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py
@@ -0,0 +1,441 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Inkling-2-Small, NVFP4/MXFP8 experts / sm_103 / attention TP4 + MoE EP4: token ids to logits.
+One engine step through the 48 decoder layers of the text model. Per layer, with `P` the
+partial residual block (bf16 between layers) and `blocks` the normalized completed blocks:
+    attention inputs   mix(blocks, P) through the input norm(s): one input on a sliding layer,
diff -- tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/weights.py
@@ -0,0 +1,430 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Weight table: Inkling-2-Small / sm_103 / attention TP4 + MoE EP4.
+Every weight the target holds, at this rank's share, with the checkpoint tensors it comes from
+and the transform on the way. `declare` allocates them (the engine materializes the storage),
+`load` fills them from the engine's lazy checkpoint view.
diff -- tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_weights.py
@@ -0,0 +1,419 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py` added +441/-0; `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/weights.py` added +430/-0; `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/paged_attention.py` added +321/-0; `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/mxfp8_moe.py` added +315/-0; `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/conv/inkling2_short_conv.py` added +307/-0; `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_nvfp4_experts.py` added +279/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_weights.py` added +419/-0; `tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/test_modeling_v2_inkling2_moe.py` added +319/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_weights.py`, `tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/test_modeling_v2_inkling2_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22656 - [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22656
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/inkling2/ops/conv/test_modeling_v2_inkling2_short_conv.py`; associated commits `6610b4154cb6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 105 files, +8035/-2093, 12363 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/inkling2/ops/conv/test_modeling_v2_inkling2_short_conv.py` modified +15/-4 (19 lines); hunks: -149,10 +149,21 @@ def test_dynamic_taps_are_per_head() -> None:; symbols: test_dynamic_taps_are_per_head, touching `test_dynamic_taps_are_per_head`; `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0 (8 lines); hunks: -966,6 +966,14 @@ class LlmRequest(tensorrt_llm.bindings.internal.batch_manag...; symbols: LlmRequest, kv_cache_retention_config, __init__, touching `LlmRequest, kv_cache_retention_config, __init__`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/inkling2/ops/conv/test_modeling_v2_inkling2_short_conv.py` modified +15/-4 (19 lines); hunks: -149,10 +149,21 @@ def test_dynamic_taps_are_per_head() -> None:; symbols: test_dynamic_taps_are_per_head
  - `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0 (8 lines); hunks: -966,6 +966,14 @@ class LlmRequest(tensorrt_llm.bindings.internal.batch_manag...; symbols: LlmRequest, kv_cache_retention_config, __init__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/inkling2/ops/conv/test_modeling_v2_inkling2_short_conv.py
@@ -149,10 +149,21 @@ def test_dynamic_taps_are_per_head() -> None:
-    args = list(_build(spec, 3, dynamic=True))
-    out = inkling2_dynamic_short_conv(*args[:3], args[3].clone(), *args[4:])
-    swapped = args[2].view(-1, 2, 4).flip(1).reshape(-1, 8).contiguous()
-    out_swapped = inkling2_dynamic_short_conv(args[0], args[1], swapped, args[3].clone(), *args[4:])
+    (
+        x,
diff -- tensorrt_llm/_torch/pyexecutor/llm_request.py
@@ -966,6 +966,14 @@ class LlmRequest(tensorrt_llm.bindings.internal.batch_manager.LlmRequest):
+    # Read-only property exposed by the native base class.
+    if TYPE_CHECKING:
+        @property
+        def kv_cache_retention_config(
+                self) -> "tllm_executor.KvCacheRetentionConfig | None":
+            ...
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/inkling2/ops/conv/test_modeling_v2_inkling2_short_conv.py` modified +15/-4
  - runtime: `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/inkling2/ops/conv/test_modeling_v2_inkling2_short_conv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22625 - [None][feat] Load Inkling 2 checkpoints for Modeling V2 targets

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22625
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/inkling2.py`; associated commits `ef375f87565b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +522/-16, 689 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/configs/inkling2.py` added +182/-0 (182 lines); hunks: -0,0 +1,182; symbols: Inkling2TextConfig, __init__, __setattr__, _derived, touching `Inkling2TextConfig, __init__, __setattr__`.
- Code diff details:
  - `tensorrt_llm/_torch/configs/inkling2.py` added +182/-0 (182 lines); hunks: -0,0 +1,182; symbols: Inkling2TextConfig, __init__, __setattr__, _derived
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/configs/inkling2.py
@@ -0,0 +1,182 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Inkling 2 configuration for Transformers versions without native `inkling2` support.
+`thinkingmachines/Inkling-2-Small` ships a composite `config.json` (`model_type: inkling2`) with
+`text_config`, `vision_config` and `mtp_config` blocks and no `auto_map`. Native
+Transformers config classes take precedence when available.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/configs/inkling2.py` added +182/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/configs/inkling2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22626 - [None][feat] Add Inkling reasoning and tool parsers and a config EOS fallback

- Status/date: merged / 2026-12-07T20:13:39Z

Inkling uses model-specific reasoning and tool block markers. The serving path adds parsers and consults checkpoint config EOS IDs when stronger generation settings do not supply them. Exercise streamed and nonstreamed mixed reasoning/tool content and single/list EOS configurations; confirm explicit sampling overrides still win.

`self._set_end_id_from_config(config_eos_token_id)` · [Changed source: `tensorrt_llm/sampling_params.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/65ff6fceae81aede14ba338921f24b9dd5be77fd/tensorrt_llm/sampling_params.py) · [Full patch, 2,378 lines, 12 files, +2090/−23](https://github.com/NVIDIA/TensorRT-LLM/pull/22626/files)

### PR #22628 - [TRTLLM-18080][feat] Serve Inkling-2-Small through the LLM API and trtllm-serve with a GSM8K gate

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22628
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-inkling-2-small-on-trtllm.md`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/config.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/cache.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py` and 13 files; associated commits `a986c58bdd99`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +1105/-31, 1333 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/inkling2/test_routing.py` added +347/-0 (347 lines); hunks: -0,0 +1,347; symbols: _pretrained, _model_config, _route, _refusal, touching `_pretrained, _model_config, _route`; `tensorrt_llm/_torch/modeling_v2/models/inkling2/routing.py` added +197/-0 (197 lines); hunks: -0,0 +1,197; symbols: _windows, span, _expert_formats, route, touching `_windows, span, _expert_formats`; `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py` modified +62/-2 (64 lines); hunks: -629,8 +629,8 @@ def test_a_cut_off_call_already_malformed_ends_at_its_first_...; -641,3 +641,63 @@ def test_a_cut_off_call_already_malformed_ends_at_its_first...; symbols: test_a_cut_off_call_already_malformed_ends_at_its_first_end_token, test_the_block_after_a_malformed_call_survives_a_cut_off, test_the_answer_after_a_malformed_call_streams_at_once, test_a_complete_call_quoting_an_end_token_stays_a_call_at_the_end_of_sampling, touching `test_a_cut_off_call_already_malformed_ends_at_its_first_end_token, test_the_block_after_a_malformed_call_survives_a_cut_off, test_the_answer_after_a_malformed_call_streams_at_once`; `tensorrt_llm/llmapi/reasoning/inkling.py` modified +23/-11 (34 lines); hunks: -158,17 +158,20 @@ class InklingInvocation:; -219,7 +222,11 @@ def rest(self) -> str:; symbols: InklingInvocation, rest, feed, touching `InklingInvocation, rest, feed`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/inkling2/test_routing.py` added +347/-0 (347 lines); hunks: -0,0 +1,347; symbols: _pretrained, _model_config, _route, _refusal
  - `tensorrt_llm/_torch/modeling_v2/models/inkling2/routing.py` added +197/-0 (197 lines); hunks: -0,0 +1,197; symbols: _windows, span, _expert_formats, route
  - `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py` modified +62/-2 (64 lines); hunks: -629,8 +629,8 @@ def test_a_cut_off_call_already_malformed_ends_at_its_first_...; -641,3 +641,63 @@ def test_a_cut_off_call_already_malformed_ends_at_its_first...; symbols: test_a_cut_off_call_already_malformed_ends_at_its_first_end_token, test_the_block_after_a_malformed_call_survives_a_cut_off, test_the_answer_after_a_malformed_call_streams_at_once, test_a_complete_call_quoting_an_end_token_stays_a_call_at_the_end_of_sampling
  - `tensorrt_llm/llmapi/reasoning/inkling.py` modified +23/-11 (34 lines); hunks: -158,17 +158,20 @@ class InklingInvocation:; -219,7 +222,11 @@ def rest(self) -> str:; symbols: InklingInvocation, rest, feed
  - `tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md` modified +27/-3 (30 lines); hunks: -28,6 +28,7; -41,10 +42,33 @@ inkling2/; symbols: main
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/inkling2/test_routing.py
@@ -0,0 +1,347 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CPU tests of the Inkling 2 route: the gated deployment is admitted, and each other one is
+refused with the condition it lacks."""
+import json
+from pathlib import Path
diff -- tensorrt_llm/_torch/modeling_v2/models/inkling2/routing.py
@@ -0,0 +1,197 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Where an Inkling2ForConditionalGeneration config lands. Read this file and you know.
+There is no built-in implementation of this architecture, so a deployment this route declines
+fails in `auto` and `require` alike, with the reason `NoTarget` states.
+"""
diff -- tests/unittest/serve/tool_parser/test_inkling_tool_parser.py
@@ -629,8 +629,8 @@ def test_a_cut_off_call_already_malformed_ends_at_its_first_end_token():
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/inkling2/test_routing.py` added +347/-0; `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py` modified +62/-2
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/inkling2/routing.py` added +197/-0; `tensorrt_llm/llmapi/reasoning/inkling.py` modified +23/-11; `tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md` modified +27/-3; `tensorrt_llm/serve/tool_parser/inkling_tool_parser.py` modified +6/-4; `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py` modified +1/-5; `tensorrt_llm/_torch/modeling_v2/models/inkling2/config.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/inkling2/test_routing.py`, `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
