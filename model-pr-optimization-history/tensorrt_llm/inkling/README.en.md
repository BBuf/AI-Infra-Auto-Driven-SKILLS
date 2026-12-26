# TensorRT-LLM Inkling Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/source/deployment-guide/deployment-guide-for-inkling-2-small-on-trtllm.md` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628), [#24052](https://github.com/NVIDIA/TensorRT-LLM/pull/24052) |
| `tensorrt_llm/_torch/configs/inkling2.py` | [#22625](https://github.com/NVIDIA/TensorRT-LLM/pull/22625) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628), [#24053](https://github.com/NVIDIA/TensorRT-LLM/pull/24053) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/config.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/cache.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/weights.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/mxfp8_moe.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#24053](https://github.com/NVIDIA/TensorRT-LLM/pull/24053) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/paged_attention.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/short_conv.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/attention/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/attention/inkling2_attention_prologue.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/attention/inkling2_paged_attention.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/conv/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/conv/inkling2_short_conv.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_mxfp8_experts.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#24053](https://github.com/NVIDIA/TensorRT-LLM/pull/24053) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_nvfp4_experts.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_router.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/residual/__init__.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/residual/inkling2_residual_mix.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tensorrt_llm/_torch/modeling_v2/models/inkling2/routing.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tensorrt_llm/llmapi/reasoning/inkling.py` | [#22626](https://github.com/NVIDIA/TensorRT-LLM/pull/22626), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628), [#23934](https://github.com/NVIDIA/TensorRT-LLM/pull/23934), [#24052](https://github.com/NVIDIA/TensorRT-LLM/pull/24052) |
| `tensorrt_llm/serve/extensions/inkling2.py` | [#24052](https://github.com/NVIDIA/TensorRT-LLM/pull/24052) |
| `tensorrt_llm/serve/parsers/tool/inkling_tool_parser.py` | [#23934](https://github.com/NVIDIA/TensorRT-LLM/pull/23934) |
| `tensorrt_llm/serve/tool_parser/inkling_tool_parser.py` | [#22626](https://github.com/NVIDIA/TensorRT-LLM/pull/22626), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628), [#23934](https://github.com/NVIDIA/TensorRT-LLM/pull/23934) |
| `tests/integration/defs/accuracy/modeling_v2/inkling2/__init__.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tests/integration/defs/accuracy/modeling_v2/inkling2/inkling_2_small_nvfp4__sm_103__tep4/__init__.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tests/integration/defs/accuracy/modeling_v2/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_accuracy.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_cache.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_modeling.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/test_weights.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/attention/test_modeling_v2_inkling2_attention_prologue.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/attention/test_modeling_v2_inkling2_paged_attention.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/conv/test_modeling_v2_inkling2_short_conv.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/test_modeling_v2_inkling2_moe.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627), [#24053](https://github.com/NVIDIA/TensorRT-LLM/pull/24053) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/ops/residual/test_modeling_v2_inkling2_residual_mix.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/test_config.py` | [#22627](https://github.com/NVIDIA/TensorRT-LLM/pull/22627) |
| `tests/unittest/_torch/modeling_v2/models/inkling2/test_routing.py` | [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628) |
| `tests/unittest/serve/extensions/test_inkling2.py` | [#21551](https://github.com/NVIDIA/TensorRT-LLM/pull/21551), [#24052](https://github.com/NVIDIA/TensorRT-LLM/pull/24052) |
| `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py` | [#22626](https://github.com/NVIDIA/TensorRT-LLM/pull/22626), [#22628](https://github.com/NVIDIA/TensorRT-LLM/pull/22628), [#23934](https://github.com/NVIDIA/TensorRT-LLM/pull/23934) |

## PR Coverage Summary

- Git timeline checked through [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f) on 2026-12-26
- Git-traced PRs: 9
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 9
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
| 2026-12-18 | [#24053](https://github.com/NVIDIA/TensorRT-LLM/pull/24053) | merged | [TRTLLM-18089][perf] Inkling 2: MXFP8 experts on block-scaled MMAs | `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/mxfp8_moe.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_mxfp8_experts.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md` |
| 2026-12-19 | [#23934](https://github.com/NVIDIA/TensorRT-LLM/pull/23934) | merged | [TRTLLM-17266][refactor] Register tool and reasoning parsers with shared NameRegistry and add DeepSeek-V3.1 / MiniMax-M2 auto coverage | `tensorrt_llm/serve/tool_parser/inkling_tool_parser.py`, `tensorrt_llm/serve/parsers/tool/inkling_tool_parser.py`, `tensorrt_llm/llmapi/reasoning/inkling.py` |
| 2026-12-19 | [#24052](https://github.com/NVIDIA/TensorRT-LLM/pull/24052) | merged | [TRTLLM-18813][feat] Inkling 2: honor the request-level reasoning_effort | `tensorrt_llm/llmapi/reasoning/inkling.py`, `tests/unittest/serve/extensions/test_inkling2.py`, `tensorrt_llm/serve/extensions/inkling2.py` |
| 2026-12-23 | [#21551](https://github.com/NVIDIA/TensorRT-LLM/pull/21551) | merged | [TRTLLM-17263][refactor] Typed chat core, converged Anthropic serving, shared app assembly, and per-dialect error renderers | `tests/unittest/serve/extensions/test_inkling2.py`, `tensorrt_llm/serve/openai_server.py`, `tensorrt_llm/serve/openai_disagg_server.py` |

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

### PR #24053 - [TRTLLM-18089][perf] Inkling 2: MXFP8 experts on block-scaled MMAs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24053
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/mxfp8_moe.py`, `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_mxfp8_experts.py`, `tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/test_modeling_v2_inkling2_moe.py`; associated commits `bbd787ac5880`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +101/-69, 351 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/mxfp8_moe.py` modified +84/-60 (144 lines); hunks: -7,13 +7,14; -79,14 +80,6 @@ def align_routes(; symbols: align_routes, _dequant_tile, _round_e4m3, _gemm1_kernel
- `tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_mxfp8_experts.py` modified +13/-5 (18 lines); hunks: -15,16 +15,22; -104,9 +110,11 @@ def __call__(; symbols: __call__
- `tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md` modified +2/-2 (4 lines); hunks: -71,5 +71,5 @@ if __name__ == "__main__":
- `tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/test_modeling_v2_inkling2_moe.py` modified +2/-2 (4 lines); hunks: -300,8 +300,8 @@ def test_mxfp8_certified_cells(cell, certifying) -> None: #...; symbols: test_mxfp8_certified_cells

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/inkling2/kernels/mxfp8_moe.py
@@ -7,13 +7,14 @@
-  up rows `2j + 1` of `w13`), with the E4M3 weights and their UE8M0 scales expanded to bf16 in the
-  kernel (exactly: an E4M3 value times a power of two is a bf16 value), fp32 accumulation, then
-  SiTU and the MXFP8 rounding of the result per 32 columns; writes `h^` `[routes, I]` bf16.
-* `gemm2`: per block and 128 hidden columns, `h^ @ down^T` in fp32, times the route's weight,
-  added atomically into the fp32 output row of its token.
+  up rows `2j + 1` of `w13`) as block-scaled MMAs of the E4M3 values and their UE8M0 scales
diff -- tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/inkling2_mxfp8_experts.py
@@ -15,16 +15,22 @@
-(`kernels/mxfp8_moe.py`): the kernels expand the E4M3 weights to bf16 in registers, which is
-exact, and accumulate in fp32, so only the summation order differs from an MXFP8 MMA. Experts'
-outputs meet in fp32 atomic adds. Nothing synchronizes with the host.
+(`kernels/mxfp8_moe.py`), as block-scaled MXFP8 MMAs with fp32 accumulation. Experts' outputs
+meet in fp32 atomic adds. Nothing synchronizes with the host.
+The op quantizes `x` with the catalog's MXFP8 kernel (`Mxfp8Quantize`, linear scale layout), which
diff -- tensorrt_llm/_torch/modeling_v2/models/inkling2/README.md
@@ -71,5 +71,5 @@ if __name__ == "__main__":
```

### PR #23934 - [TRTLLM-17266][refactor] Register tool and reasoning parsers with shared NameRegistry and add DeepSeek-V3.1 / MiniMax-M2 auto coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23934
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/llmapi/reasoning/inkling.py`, `tensorrt_llm/serve/parsers/tool/inkling_tool_parser.py`, `tensorrt_llm/serve/tool_parser/inkling_tool_parser.py`, `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py`; associated commits `7f4a8c18431e`
- Generated inventory (not a manual audit): GitHub files API, 137 files, +12170/-8599, 22610 patch lines available.

- `tensorrt_llm/serve/tool_parser/inkling_tool_parser.py` modified +10/-310 (320 lines); hunks: -1,316 +1,16; symbols: _reject_constant, InklingToolParser, __init__, has_tool_call
- `tensorrt_llm/serve/parsers/tool/inkling_tool_parser.py` added +318/-0 (318 lines); hunks: -0,0 +1,318; symbols: _reject_constant, InklingToolParser, __init__, has_tool_call
- `tensorrt_llm/llmapi/reasoning/inkling.py` modified +5/-7 (12 lines); hunks: -27,7 +27,7; -37,11 +37,9; symbols: _is_json, InklingReasoningParser
- `tests/unittest/serve/tool_parser/test_inkling_tool_parser.py` modified +3/-3 (6 lines); hunks: -31,6 +31,7; -42,10 +43,9

```diff
diff -- tensorrt_llm/serve/tool_parser/inkling_tool_parser.py
@@ -1,316 +1,16 @@
-# Adapted from https://github.com/sgl-project/sglang/blob/e2cf21b9e5615e1b485dcbb8f4cd6a56889010ae/python/sglang/srt/function_call/inkling_detector.py
-#
-# Licensed under the Apache License, Version 2.0 (the "License");
-# you may not use this file except in compliance with the License.
-# You may obtain a copy of the License at
-#
diff -- tensorrt_llm/serve/parsers/tool/inkling_tool_parser.py
@@ -0,0 +1,318 @@
+# Adapted from https://github.com/sgl-project/sglang/blob/e2cf21b9e5615e1b485dcbb8f4cd6a56889010ae/python/sglang/srt/function_call/inkling_detector.py
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
diff -- tensorrt_llm/llmapi/reasoning/inkling.py
@@ -27,7 +27,7 @@
```

### PR #24052 - [TRTLLM-18813][feat] Inkling 2: honor the request-level reasoning_effort

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24052
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-inkling-2-small-on-trtllm.md`, `tensorrt_llm/llmapi/reasoning/inkling.py`, `tensorrt_llm/serve/extensions/inkling2.py`, `tests/unittest/serve/extensions/test_inkling2.py`; associated commits `35574414044c`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +385/-8, 441 patch lines available.

- `tensorrt_llm/llmapi/reasoning/inkling.py` modified +3/-3 (6 lines); hunks: -354,9 +354,9 @@ class InklingReasoningParser(BaseReasoningParser):; symbols: InklingReasoningParser
- `tests/unittest/serve/extensions/test_inkling2.py` added +286/-0 (286 lines); hunks: -0,0 +1,286; symbols: make_request, apply, test_registered_for_the_inkling2_model_type, TestChatCompletionsEffort
- `tensorrt_llm/serve/extensions/inkling2.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: normalize_inkling2_effort, Inkling2ServingExtension, normalize_reasoning_effort, apply_chat_extensions
- `docs/source/deployment-guide/deployment-guide-for-inkling-2-small-on-trtllm.md` modified +4/-5 (9 lines); hunks: -210,20 +210,20 @@ With `"stream": true`, the reasoning arrives first, in `de...; -305,7 +305,6 @@ The InferenceX protocol sends each problem through the chat...

```diff
diff -- tensorrt_llm/llmapi/reasoning/inkling.py
@@ -354,9 +354,9 @@ class InklingReasoningParser(BaseReasoningParser):
-    budget is rejected on every route; Anthropic clients send thinking "adaptive" or set the effort
-    through `output_config`, and "disabled" changes nothing, since the chat template reads only the
-    reasoning effort. Structured output (a `response_format` other than a structural tag, a
+    budget is rejected on every route. Anthropic clients send thinking "adaptive" or "disabled", or
+    set the effort through `output_config`. The `inkling2` serving extension maps "disabled" to
+    effort none. Structured output (a `response_format` other than a structural tag, a
diff -- tests/unittest/serve/extensions/test_inkling2.py
@@ -0,0 +1,286 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/serve/extensions/inkling2.py
@@ -0,0 +1,88 @@
```

### PR #21551 - [TRTLLM-17263][refactor] Typed chat core, converged Anthropic serving, shared app assembly, and per-dialect error renderers

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21551
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/serve/extensions/test_inkling2.py`; associated commits `97fb30137a51`
- Generated inventory (not a manual audit): GitHub files API, 66 files, +6788/-1247, 9437 patch lines available.

- `tests/unittest/serve/extensions/test_inkling2.py` modified +2/-2 (4 lines); hunks: -25,8 +25,8
- `tensorrt_llm/serve/openai_server.py` modified +235/-544 (779 lines); hunks: -6,6 +6,7; -24,12 +25,12; symbols: resolve_spec_decode_num_spec_tokens, _AggregatedChatBackend, __init__, create_chat_completion
- `tensorrt_llm/serve/openai_disagg_server.py` modified +256/-139 (395 lines); hunks: -15,14 +15,16; -41,16 +43,14; symbols: _upstream_error_message, _envelope_message, _wrap_accepts_hold_headers, _close_streaming_response
- `tensorrt_llm/serve/api/anthropic/serving.py` added +357/-0 (357 lines); hunks: -0,0 +1,357; symbols: here, _error_type, AnthropicMessagesServing, serves
- `tensorrt_llm/serve/_base/errors.py` added +348/-0 (348 lines); hunks: -0,0 +1,348; symbols: error_body, ServingError, __init__, serving_error
- `tensorrt_llm/serve/exception_handling/register.py` added +284/-0 (284 lines); hunks: -0,0 +1,284; symbols: route_dialect, mark, dialect_of, ErrorRenderers
- `tensorrt_llm/serve/_base/request_context.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: RequestContext, __init__, from_http, internal
- `tensorrt_llm/serve/_base/app_builder.py` added +153/-0 (153 lines); hunks: -0,0 +1,153; symbols: build_http_app, and, for, serve_uvicorn

```diff
diff -- tests/unittest/serve/extensions/test_inkling2.py
@@ -25,8 +25,8 @@
-from tensorrt_llm.serve.anthropic_adapter import convert_anthropic_request
-from tensorrt_llm.serve.anthropic_protocol import AnthropicMessagesRequest
+from tensorrt_llm.serve.api.anthropic.adapter import convert_anthropic_request
+from tensorrt_llm.serve.api.anthropic.protocol import AnthropicMessagesRequest
diff -- tensorrt_llm/serve/openai_server.py
@@ -6,6 +6,7 @@
+import dataclasses
@@ -24,12 +25,12 @@
-from typing import (Annotated, Any, AsyncGenerator, AsyncIterator, Callable,
-                    Dict, List, Optional, Tuple, TypeVar, Union)
+from typing import (Annotated, Any, AsyncIterator, Callable, Dict, List,
+                    Optional, TypeVar, Union)
diff -- tensorrt_llm/serve/openai_disagg_server.py
@@ -15,14 +15,16 @@
+import functools
+import inspect
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
