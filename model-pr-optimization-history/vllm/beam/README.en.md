# vLLM Reflection Beam Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#62057](https://github.com/vllm-project/vllm/pull/62057), [#70814](https://github.com/vllm-project/vllm/pull/70814), [#72438](https://github.com/vllm-project/vllm/pull/72438) |
| `vllm/models/beam/__init__.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057), [#62074](https://github.com/vllm-project/vllm/pull/62074) |
| `vllm/models/beam/amd/__init__.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057) |
| `vllm/models/beam/amd/activation.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057) |
| `vllm/models/beam/amd/attention.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057) |
| `vllm/models/beam/amd/attention_ops.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057), [#72734](https://github.com/vllm-project/vllm/pull/72734) |
| `vllm/models/beam/amd/dflash2.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057) |
| `vllm/models/beam/amd/dflash2_context_ops.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057) |
| `vllm/models/beam/amd/dflash2_conv_ops.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057), [#72734](https://github.com/vllm-project/vllm/pull/72734) |
| `vllm/models/beam/amd/layernorm.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057) |
| `vllm/models/beam/amd/model.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057), [#65764](https://github.com/vllm-project/vllm/pull/65764) |
| `vllm/models/beam/amd/moe.py` | [#62057](https://github.com/vllm-project/vllm/pull/62057), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66859](https://github.com/vllm-project/vllm/pull/66859) |
| `vllm/models/beam/nvidia/__init__.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074) |
| `vllm/models/beam/nvidia/activation.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074) |
| `vllm/models/beam/nvidia/allreduce.py` | [#62366](https://github.com/vllm-project/vllm/pull/62366) |
| `vllm/models/beam/nvidia/attention.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074), [#62366](https://github.com/vllm-project/vllm/pull/62366), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#65764](https://github.com/vllm-project/vllm/pull/65764) |
| `vllm/models/beam/nvidia/attention_ops.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#72734](https://github.com/vllm-project/vllm/pull/72734) |
| `vllm/models/beam/nvidia/attention_ops_cutedsl.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074) |
| `vllm/models/beam/nvidia/dflash2.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074), [#63205](https://github.com/vllm-project/vllm/pull/63205), [#64357](https://github.com/vllm-project/vllm/pull/64357), [#64692](https://github.com/vllm-project/vllm/pull/64692), [#64916](https://github.com/vllm-project/vllm/pull/64916), [#72349](https://github.com/vllm-project/vllm/pull/72349) |
| `vllm/models/beam/nvidia/dflash2_conv_ops.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074), [#72734](https://github.com/vllm-project/vllm/pull/72734) |
| `vllm/models/beam/nvidia/layernorm.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074), [#62366](https://github.com/vllm-project/vllm/pull/62366), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/beam/nvidia/model.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074), [#62366](https://github.com/vllm-project/vllm/pull/62366), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#65764](https://github.com/vllm-project/vllm/pull/65764) |
| `vllm/models/beam/nvidia/moe.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074), [#62366](https://github.com/vllm-project/vllm/pull/62366), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66859](https://github.com/vllm-project/vllm/pull/66859) |
| `vllm/models/beam/nvidia/projection.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074) |
| `vllm/parser/beam.py` | [#62052](https://github.com/vllm-project/vllm/pull/62052), [#66156](https://github.com/vllm-project/vllm/pull/66156), [#73973](https://github.com/vllm-project/vllm/pull/73973) |
| `vllm/reasoning/beam_reasoning_parser.py` | [#62052](https://github.com/vllm-project/vllm/pull/62052) |
| `vllm/tool_parsers/beam_tool_parser.py` | [#62052](https://github.com/vllm-project/vllm/pull/62052) |
| `vllm/transformers_utils/configs/beam.py` | [#62074](https://github.com/vllm-project/vllm/pull/62074), [#65158](https://github.com/vllm-project/vllm/pull/65158) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 18
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 19
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-16 | [#62052](https://github.com/vllm-project/vllm/pull/62052) | merged | [Frontend] Add the Beam reasoning and tool parsers | `vllm/reasoning/beam_reasoning_parser.py`, `vllm/tool_parsers/beam_tool_parser.py`, `vllm/parser/beam.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` |
| 2026-10-19 | [#62074](https://github.com/vllm-project/vllm/pull/62074) | merged | [Model] Add Reflection Beam | `vllm/models/beam/nvidia/attention_ops_cutedsl.py`, `vllm/models/beam/nvidia/dflash2.py`, `vllm/models/beam/nvidia/model.py` |
| 2026-10-22 | [#62366](https://github.com/vllm-project/vllm/pull/62366) | merged | [Model][Perf] Fuse Beam's TP all-reduce with its sandwich norms and MoE finalize | `vllm/models/beam/nvidia/allreduce.py`, `vllm/models/beam/nvidia/model.py`, `vllm/models/beam/nvidia/moe.py` |
| 2026-10-30 | [#63205](https://github.com/vllm-project/vllm/pull/63205) | merged | [Model Runner V2][Spec Decode] Speculator config classes and custom speculators | `vllm/model_executor/models/qwen3_dflash2.py`, `vllm/models/beam/nvidia/dflash2.py` |
| 2026-10-30 | [#64357](https://github.com/vllm-project/vllm/pull/64357) | merged | [Model Loader] Run the model-level post-load hook once at the end of every load and reload | `vllm/models/beam/nvidia/dflash2.py`, `tests/v1/spec_decode/test_dflash2.py` |
| 2026-11-02 | [#64692](https://github.com/vllm-project/vllm/pull/64692) | merged | [Model Loader] Refill weight-derived tensors in place on every post-load rerun | `vllm/models/beam/nvidia/dflash2.py` |
| 2026-11-03 | [#64916](https://github.com/vllm-project/vllm/pull/64916) | merged | [Spec Decode][Perf] Fuse DFlash2 candidate edge scoring into a Triton kernel | `vllm/model_executor/models/qwen3_dflash2.py`, `vllm/models/beam/nvidia/dflash2.py`, `tests/v1/spec_decode/test_dflash2.py` |
| 2026-11-04 | [#62057](https://github.com/vllm-project/vllm/pull/62057) | merged | [ROCm][Model] Add Beam 1.0 support on ROCm | `vllm/models/beam/amd/dflash2.py`, `vllm/models/beam/amd/model.py`, `vllm/models/beam/amd/attention_ops.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v4/amd/mono/stages/moe.py`, `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/attention.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-12 | [#66859](https://github.com/vllm-project/vllm/pull/66859) | merged | [MoE] Replace routed-scale bool flags with a RoutedScaleMode enum | `vllm/model_executor/models/transformers/moe.py`, `vllm/models/beam/amd/moe.py`, `vllm/models/beam/nvidia/moe.py` |
| 2026-11-24 | [#66156](https://github.com/vllm-project/vllm/pull/66156) | merged | [Frontend] Accept `reasoning_content` and `join` in response templates | `vllm/parser/beam.py` |
| 2026-11-30 | [#70814](https://github.com/vllm-project/vllm/pull/70814) | merged | [Recipe] Beam 1.0: add Iris Cyber Probe and Content Guard | `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` |
| 2026-12-02 | [#65764](https://github.com/vllm-project/vllm/pull/65764) | merged | [Model] Add LoRA support for Reflection Beam | `vllm/models/beam/nvidia/attention.py`, `vllm/models/beam/nvidia/model.py`, `vllm/models/beam/amd/model.py` |
| 2026-12-11 | [#72349](https://github.com/vllm-project/vllm/pull/72349) | merged | [Perf][Spec Decode] Qwen3 DFlash/DSpark draft: fuse QK-norm/RoPE/KV writes | `vllm/models/beam/nvidia/dflash2.py`, `tests/v1/spec_decode/test_dflash2.py` |
| 2026-12-16 | [#72438](https://github.com/vllm-project/vllm/pull/72438) | merged | [Frontend][Rust Frontend] No default engine startup deadline | `recipes/models/reflection/Beam-1.0-501B-A23B.yaml`, `vllm/v1/engine/core_client.py`, `vllm/v1/utils.py` |
| 2026-12-17 | [#72734](https://github.com/vllm-project/vllm/pull/72734) | merged | [Bugfix][Model] Pin Beam Triton reduction configs under VLLM_BATCH_INVARIANT=1 | `vllm/models/beam/amd/dflash2_conv_ops.py`, `vllm/models/beam/nvidia/dflash2_conv_ops.py`, `vllm/models/beam/amd/attention_ops.py` |
| 2026-12-21 | [#73973](https://github.com/vllm-project/vllm/pull/73973) | merged | [Bugfix][Frontend] Fix Beam parser crash on named custom tool choice | `vllm/parser/beam.py` |

## Per-PR Diff Audit Cards

### PR #62052 - [Frontend] Add the Beam reasoning and tool parsers

- Link: https://github.com/vllm-project/vllm/pull/62052
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/parser/beam.py`, `vllm/reasoning/beam_reasoning_parser.py`, `vllm/tool_parsers/beam_tool_parser.py`; associated commits `153a17166e5d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +4463/-91, 5047 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/beam_reasoning_parser.py` added +6/-0 (6 lines); hunks: -0,0 +1,6; `vllm/tool_parsers/beam_tool_parser.py` added +6/-0 (6 lines); hunks: -0,0 +1,6; `vllm/parser/beam.py` added +262/-0 (262 lines); hunks: -0,0 +1,262; symbols: _named_tool, _starts_message, _open_field, BeamReasoningParser, touching `_named_tool, _starts_message, _open_field`.
- Code diff details:
  - `vllm/reasoning/beam_reasoning_parser.py` added +6/-0 (6 lines); hunks: -0,0 +1,6
  - `vllm/tool_parsers/beam_tool_parser.py` added +6/-0 (6 lines); hunks: -0,0 +1,6
  - `vllm/parser/beam.py` added +262/-0 (262 lines); hunks: -0,0 +1,262; symbols: _named_tool, _starts_message, _open_field, BeamReasoningParser
- Key code excerpts:

```diff
diff -- vllm/reasoning/beam_reasoning_parser.py
@@ -0,0 +1,6 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from vllm.parser.beam import BeamReasoningParser
+__all__ = ["BeamReasoningParser"]
diff -- vllm/tool_parsers/beam_tool_parser.py
@@ -0,0 +1,6 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from vllm.parser.beam import BeamToolParser
+__all__ = ["BeamToolParser"]
diff -- vllm/parser/beam.py
@@ -0,0 +1,262 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Parser for Beam checkpoints."""
+from __future__ import annotations
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/beam_reasoning_parser.py` added +6/-0; `vllm/tool_parsers/beam_tool_parser.py` added +6/-0; `vllm/parser/beam.py` added +262/-0
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/beam_reasoning_parser.py`, `vllm/tool_parsers/beam_tool_parser.py`, `vllm/parser/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/reflection/Beam-1.0-501B-A23B.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` added +367/-0 (367 lines); hunks: -0,0 +1,367.
- Code diff details:
  - `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` added +367/-0 (367 lines); hunks: -0,0 +1,367
- Key code excerpts:

```diff
diff -- recipes/models/reflection/Beam-1.0-501B-A23B.yaml
@@ -0,0 +1,367 @@
+meta:
+  title: "Beam-1.0-501B-A23B"
+  slug: "beam-1.0-501b-a23b"
+  provider: "Reflection"
+  description: "Reflection's Beam — a sparse MoE language model (501B total / 23B active) with hybrid sliding-window + NoPE full attention, a 1M-token window, Harmony-format reaso
+  date_added: 2026-10-16
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` added +367/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/reflection/Beam-1.0-501B-A23B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62074 - [Model] Add Reflection Beam

- Link: https://github.com/vllm-project/vllm/pull/62074
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/__init__.py`, `vllm/models/beam/nvidia/__init__.py`, `vllm/models/beam/nvidia/activation.py`, `vllm/models/beam/nvidia/attention.py`, `vllm/models/beam/nvidia/attention_ops.py` and 14 files; associated commits `b0d61e5d2656`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +4482/-46, 4720 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/beam/nvidia/attention_ops_cutedsl.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: _asm, ld_v4, make_policy, st_v4_hint, touching `_asm, ld_v4, make_policy`; `vllm/models/beam/nvidia/dflash2.py` added +623/-0 (623 lines); hunks: -0,0 +1,623; symbols: DFlash2BeamAttention, __init__, forward, DFlash2BeamMLP, touching `DFlash2BeamAttention, __init__, forward`; `vllm/models/beam/nvidia/model.py` added +411/-0 (411 lines); hunks: -0,0 +1,411; symbols: _depth_scaled_coeffs, BeamDecoderLayer, __init__, forward, touching `_depth_scaled_coeffs, BeamDecoderLayer, __init__`; `vllm/models/beam/nvidia/attention_ops.py` added +250/-0 (250 lines); hunks: -0,0 +1,250; symbols: _output_gate_kernel, beam_output_gate, _qk_norm_rope_kernel, beam_qk_norm_rope, touching `_output_gate_kernel, beam_output_gate, _qk_norm_rope_kernel`.
- Code diff details:
  - `vllm/models/beam/nvidia/attention_ops_cutedsl.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: _asm, ld_v4, make_policy, st_v4_hint
  - `vllm/models/beam/nvidia/dflash2.py` added +623/-0 (623 lines); hunks: -0,0 +1,623; symbols: DFlash2BeamAttention, __init__, forward, DFlash2BeamMLP
  - `vllm/models/beam/nvidia/model.py` added +411/-0 (411 lines); hunks: -0,0 +1,411; symbols: _depth_scaled_coeffs, BeamDecoderLayer, __init__, forward
  - `vllm/models/beam/nvidia/attention_ops.py` added +250/-0 (250 lines); hunks: -0,0 +1,250; symbols: _output_gate_kernel, beam_output_gate, _qk_norm_rope_kernel, beam_qk_norm_rope
  - `vllm/models/beam/nvidia/attention.py` added +219/-0 (219 lines); hunks: -0,0 +1,219; symbols: use_merged_qkv_gate, BeamAttention, __init__, warmup_projection
- Key code excerpts:

```diff
diff -- vllm/models/beam/nvidia/attention_ops_cutedsl.py
@@ -0,0 +1,766 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Bit-exact BF16 output gate in CuTe DSL."""
+from collections.abc import Callable
+import cuda.bindings.driver as cuda
+import cutlass
diff -- vllm/models/beam/nvidia/dflash2.py
@@ -0,0 +1,623 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DFlash2 draft model for Beam targets.
+A DFlash2 drafter predicts a block of tokens at once from hidden states the
+Beam target captures at `dflash_config.target_layer_ids`, then a low-rank
+candidate selector rescores the top-k tokens at each block position against
diff -- vllm/models/beam/nvidia/model.py
@@ -0,0 +1,411 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/beam/nvidia/attention_ops_cutedsl.py` added +766/-0; `vllm/models/beam/nvidia/dflash2.py` added +623/-0; `vllm/models/beam/nvidia/model.py` added +411/-0; `vllm/models/beam/nvidia/attention_ops.py` added +250/-0; `vllm/models/beam/nvidia/attention.py` added +219/-0; `vllm/models/beam/nvidia/layernorm.py` added +184/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/beam/nvidia/attention_ops_cutedsl.py`, `vllm/models/beam/nvidia/dflash2.py`, `vllm/models/beam/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62366 - [Model][Perf] Fuse Beam's TP all-reduce with its sandwich norms and MoE finalize

- Link: https://github.com/vllm-project/vllm/pull/62366
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/nvidia/allreduce.py`, `vllm/models/beam/nvidia/attention.py`, `vllm/models/beam/nvidia/layernorm.py`, `vllm/models/beam/nvidia/model.py`, `vllm/models/beam/nvidia/moe.py`; associated commits `e4e6bcaae602`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1894/-9, 2097 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/beam/nvidia/allreduce.py` added +244/-0 (244 lines); hunks: -0,0 +1,244; symbols: BeamAllReduceWorkspace, create, __init__, beam_allreduce_norm_residual_norm, touching `BeamAllReduceWorkspace, create, __init__`; `vllm/models/beam/nvidia/model.py` modified +69/-6 (75 lines); hunks: -11,14 +11,20; -44,6 +50,11; symbols: __init__, forward, touching `__init__, forward`; `vllm/models/beam/nvidia/moe.py` modified +27/-2 (29 lines); hunks: -6,6 +6,7; -25,6 +26,7 @@ def __init__(; symbols: __init__, forward, BeamSparseMoeBlock, touching `__init__, forward, BeamSparseMoeBlock`; `vllm/models/beam/nvidia/layernorm.py` modified +8/-1 (9 lines); hunks: -117,10 +117,13 @@ def _norm_residual_norm_kernel(; -150,6 +153,8 @@ def beam_norm_residual_norm(; symbols: _norm_residual_norm_kernel, beam_norm_residual_norm, touching `_norm_residual_norm_kernel, beam_norm_residual_norm`.
- Code diff details:
  - `vllm/models/beam/nvidia/allreduce.py` added +244/-0 (244 lines); hunks: -0,0 +1,244; symbols: BeamAllReduceWorkspace, create, __init__, beam_allreduce_norm_residual_norm
  - `vllm/models/beam/nvidia/model.py` modified +69/-6 (75 lines); hunks: -11,14 +11,20; -44,6 +50,11; symbols: __init__, forward
  - `vllm/models/beam/nvidia/moe.py` modified +27/-2 (29 lines); hunks: -6,6 +6,7; -25,6 +26,7 @@ def __init__(; symbols: __init__, forward, BeamSparseMoeBlock
  - `vllm/models/beam/nvidia/layernorm.py` modified +8/-1 (9 lines); hunks: -117,10 +117,13 @@ def _norm_residual_norm_kernel(; -150,6 +153,8 @@ def beam_norm_residual_norm(; symbols: _norm_residual_norm_kernel, beam_norm_residual_norm
  - `vllm/models/beam/nvidia/attention.py` modified +2/-0 (2 lines); hunks: -48,6 +48,7 @@ def __init__(; -104,6 +105,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/beam/nvidia/allreduce.py
@@ -0,0 +1,244 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""MNNVL all-reduce with Beam's FP32 sandwich-norm epilogue."""
+import torch
+import torch.distributed as dist
+from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
diff -- vllm/models/beam/nvidia/model.py
@@ -11,14 +11,20 @@
+from functools import partial
-from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
+from vllm.distributed import (
+    get_pp_group,
+    get_tensor_model_parallel_world_size,
+    get_tp_group,
diff -- vllm/models/beam/nvidia/moe.py
@@ -6,6 +6,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/beam/nvidia/allreduce.py` added +244/-0; `vllm/models/beam/nvidia/model.py` modified +69/-6; `vllm/models/beam/nvidia/moe.py` modified +27/-2; `vllm/models/beam/nvidia/layernorm.py` modified +8/-1; `vllm/models/beam/nvidia/attention.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/beam/nvidia/allreduce.py`, `vllm/models/beam/nvidia/model.py`, `vllm/models/beam/nvidia/moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63205 - [Model Runner V2][Spec Decode] Speculator config classes and custom speculators

- Link: https://github.com/vllm-project/vllm/pull/63205
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/nvidia/dflash2.py`; associated commits `42379a4c246c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 67 files, +2164/-874, 4150 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/qwen3_dflash2.py` modified +4/-0 (4 lines); hunks: -13,6 +13,7; -397,6 +398,9 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, DFlash2Qwen3ForCausalLM, __init__, touching `embed_input_ids, DFlash2Qwen3ForCausalLM, __init__`; `vllm/models/beam/nvidia/dflash2.py` modified +4/-0 (4 lines); hunks: -44,6 +44,7; -540,6 +541,9 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, DFlash2BeamForCausalLM, touching `load_weights, DFlash2BeamForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/qwen3_dflash2.py` modified +4/-0 (4 lines); hunks: -13,6 +13,7; -397,6 +398,9 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, DFlash2Qwen3ForCausalLM, __init__
  - `vllm/models/beam/nvidia/dflash2.py` modified +4/-0 (4 lines); hunks: -44,6 +44,7; -540,6 +541,9 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, DFlash2BeamForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/qwen3_dflash2.py
@@ -13,6 +13,7 @@
+from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
@@ -397,6 +398,9 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
+    # The speculator this is a draft model of (see SpeculativeDraftModel).
+    speculator_config_class = DFlash2SpeculatorConfig
diff -- vllm/models/beam/nvidia/dflash2.py
@@ -44,6 +44,7 @@
+from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
@@ -540,6 +541,9 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+    # The speculator this is a draft model of (see SpeculativeDraftModel).
+    speculator_config_class = DFlash2SpeculatorConfig
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/qwen3_dflash2.py` modified +4/-0; `vllm/models/beam/nvidia/dflash2.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/qwen3_dflash2.py`, `vllm/models/beam/nvidia/dflash2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64357 - [Model Loader] Run the model-level post-load hook once at the end of every load and reload

- Link: https://github.com/vllm-project/vllm/pull/64357
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/nvidia/dflash2.py`; associated commits `14a5bb4adcc8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +513/-482, 1775 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/beam/nvidia/dflash2.py` modified +3/-1 (4 lines); hunks: -622,6 +622,8 @@ def compute_candidates(; symbols: compute_candidates, load_weights, process_weights_after_loading, touching `compute_candidates, load_weights, process_weights_after_loading`; `tests/v1/spec_decode/test_dflash2.py` modified +2/-0 (2 lines); hunks: -609,6 +609,7 @@ def test_beam_dflash2_loads_every_checkpoint_tensor(monkeypa...; -765,6 +766,7 @@ def forward(self, hidden_states):; symbols: test_beam_dflash2_loads_every_checkpoint_tensor, forward, touching `test_beam_dflash2_loads_every_checkpoint_tensor, forward`.
- Code diff details:
  - `vllm/models/beam/nvidia/dflash2.py` modified +3/-1 (4 lines); hunks: -622,6 +622,8 @@ def compute_candidates(; symbols: compute_candidates, load_weights, process_weights_after_loading
  - `tests/v1/spec_decode/test_dflash2.py` modified +2/-0 (2 lines); hunks: -609,6 +609,7 @@ def test_beam_dflash2_loads_every_checkpoint_tensor(monkeypa...; -765,6 +766,7 @@ def forward(self, hidden_states):; symbols: test_beam_dflash2_loads_every_checkpoint_tensor, forward
- Key code excerpts:

```diff
diff -- vllm/models/beam/nvidia/dflash2.py
@@ -622,6 +622,8 @@ def compute_candidates(
-        self.model.build_context_kv_weights()
+    def process_weights_after_loading(self) -> None:
+        self.model.build_context_kv_weights()
diff -- tests/v1/spec_decode/test_dflash2.py
@@ -609,6 +609,7 @@ def test_beam_dflash2_loads_every_checkpoint_tensor(monkeypatch):
+    model.process_weights_after_loading()  # builds the context K/V weights
@@ -765,6 +766,7 @@ def forward(self, hidden_states):
+        _context_kv_proj=None,  # no MXFP8 context projection
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/beam/nvidia/dflash2.py` modified +3/-1
  - tests: `tests/v1/spec_decode/test_dflash2.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/v1/spec_decode/test_dflash2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64692 - [Model Loader] Refill weight-derived tensors in place on every post-load rerun

- Link: https://github.com/vllm-project/vllm/pull/64692
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/nvidia/dflash2.py`; associated commits `26d198bd56ae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 74 files, +1140/-274, 2624 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/beam/nvidia/dflash2.py` modified +5/-6 (11 lines); hunks: -44,6 +44,7; -387,12 +388,10 @@ def build_context_kv_weights(self) -> None:; symbols: build_context_kv_weights, precompute_and_store_context_kv, touching `build_context_kv_weights, precompute_and_store_context_kv`.
- Code diff details:
  - `vllm/models/beam/nvidia/dflash2.py` modified +5/-6 (11 lines); hunks: -44,6 +44,7; -387,12 +388,10 @@ def build_context_kv_weights(self) -> None:; symbols: build_context_kv_weights, precompute_and_store_context_kv
- Key code excerpts:

```diff
diff -- vllm/models/beam/nvidia/dflash2.py
@@ -44,6 +44,7 @@
+from vllm.model_executor.utils import refill_derived
@@ -387,12 +388,10 @@ def build_context_kv_weights(self) -> None:
-        self._context_kv_weight = torch.cat(
-            [attn.qkv_proj.weight[attn.q_size :] for attn in attns]
-        )
-        self._context_k_norm_weight = torch.stack(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/beam/nvidia/dflash2.py` modified +5/-6
- Risk and verification: Runtime changes concentrate in `vllm/models/beam/nvidia/dflash2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64916 - [Spec Decode][Perf] Fuse DFlash2 candidate edge scoring into a Triton kernel

- Link: https://github.com/vllm-project/vllm/pull/64916
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/nvidia/dflash2.py`; associated commits `7b5492075db2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +164/-100, 334 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/qwen3_dflash2.py` modified +145/-1 (146 lines); hunks: -288,6 +288,121 @@ def forward(; -296,6 +411,35 @@ def _score_edges(; symbols: forward, _dflash2_score_edges_kernel, _score_edges_output, dflash2_score_edges_impl, touching `forward, _dflash2_score_edges_kernel, _score_edges_output`; `vllm/models/beam/nvidia/dflash2.py` modified +2/-4 (6 lines); hunks: -38,7 +38,7; -47,8 +47,6; symbols: forward, touching `forward`; `tests/v1/spec_decode/test_dflash2.py` modified +17/-10 (27 lines); hunks: -9,7 +9,11; -286,28 +290,31 @@ def test_selector_edges_match_sequential_reference():; symbols: test_selector_edges_match_sequential_reference, test_beam_fused_candidate_edges, test_fused_score_edges_match_reference, touching `test_selector_edges_match_sequential_reference, test_beam_fused_candidate_edges, test_fused_score_edges_match_reference`.
- Code diff details:
  - `vllm/model_executor/models/qwen3_dflash2.py` modified +145/-1 (146 lines); hunks: -288,6 +288,121 @@ def forward(; -296,6 +411,35 @@ def _score_edges(; symbols: forward, _dflash2_score_edges_kernel, _score_edges_output, dflash2_score_edges_impl
  - `vllm/models/beam/nvidia/dflash2.py` modified +2/-4 (6 lines); hunks: -38,7 +38,7; -47,8 +47,6; symbols: forward
  - `tests/v1/spec_decode/test_dflash2.py` modified +17/-10 (27 lines); hunks: -9,7 +9,11; -286,28 +290,31 @@ def test_selector_edges_match_sequential_reference():; symbols: test_selector_edges_match_sequential_reference, test_beam_fused_candidate_edges, test_fused_score_edges_match_reference
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/qwen3_dflash2.py
@@ -288,6 +288,121 @@ def forward(
+@triton.jit
+def _dflash2_score_edges_kernel(
+    predecessor_ptr,
+    successor_ptr,
+    candidate_ptr,
+    unary_ptr,
diff -- vllm/models/beam/nvidia/dflash2.py
@@ -38,7 +38,7 @@
-from vllm.model_executor.models.qwen3_dflash2 import DFlashGroupedConv
+from vllm.model_executor.models.qwen3_dflash2 import DFlashGroupedConv, _score_edges
@@ -47,8 +47,6 @@
-from .dflash2_ops import candidate_edges
@@ -297,7 +295,7 @@ def forward(
-        return candidate_edges(
diff -- tests/v1/spec_decode/test_dflash2.py
@@ -9,7 +9,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/qwen3_dflash2.py` modified +145/-1; `vllm/models/beam/nvidia/dflash2.py` modified +2/-4
  - tests: `tests/v1/spec_decode/test_dflash2.py` modified +17/-10
- Risk and verification: The selected diff files include tests in `tests/v1/spec_decode/test_dflash2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62057 - [ROCm][Model] Add Beam 1.0 support on ROCm

- Link: https://github.com/vllm-project/vllm/pull/62057
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/reflection/Beam-1.0-501B-A23B.yaml`, `vllm/models/beam/__init__.py`, `vllm/models/beam/amd/__init__.py`, `vllm/models/beam/amd/activation.py`, `vllm/models/beam/amd/attention.py` and 12 files; associated commits `c5d1d77d2bd5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +2256/-70, 2677 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/beam/amd/dflash2.py` added +611/-0 (611 lines); hunks: -0,0 +1,611; symbols: DFlash2BeamAttention, __init__, forward, DFlash2BeamMLP, touching `DFlash2BeamAttention, __init__, forward`; `vllm/models/beam/amd/model.py` added +371/-0 (371 lines); hunks: -0,0 +1,371; symbols: _depth_scaled_coeffs, BeamDecoderLayer, __init__, forward, touching `_depth_scaled_coeffs, BeamDecoderLayer, __init__`; `vllm/models/beam/amd/attention_ops.py` added +251/-0 (251 lines); hunks: -0,0 +1,251; symbols: _output_gate_kernel, beam_output_gate, _qk_norm_rope_kernel, beam_qk_norm_rope, touching `_output_gate_kernel, beam_output_gate, _qk_norm_rope_kernel`; `vllm/models/beam/amd/layernorm.py` added +205/-0 (205 lines); hunks: -0,0 +1,205; symbols: RMSNorm, __init__, forward, _rms_norm_kernel, touching `RMSNorm, __init__, forward`.
- Code diff details:
  - `vllm/models/beam/amd/dflash2.py` added +611/-0 (611 lines); hunks: -0,0 +1,611; symbols: DFlash2BeamAttention, __init__, forward, DFlash2BeamMLP
  - `vllm/models/beam/amd/model.py` added +371/-0 (371 lines); hunks: -0,0 +1,371; symbols: _depth_scaled_coeffs, BeamDecoderLayer, __init__, forward
  - `vllm/models/beam/amd/attention_ops.py` added +251/-0 (251 lines); hunks: -0,0 +1,251; symbols: _output_gate_kernel, beam_output_gate, _qk_norm_rope_kernel, beam_qk_norm_rope
  - `vllm/models/beam/amd/layernorm.py` added +205/-0 (205 lines); hunks: -0,0 +1,205; symbols: RMSNorm, __init__, forward, _rms_norm_kernel
  - `vllm/models/beam/amd/attention.py` added +202/-0 (202 lines); hunks: -0,0 +1,202; symbols: use_merged_qkv_gate, BeamAttention, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/beam/amd/dflash2.py
@@ -0,0 +1,611 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DFlash2 draft model for Beam targets.
+A DFlash2 drafter predicts a block of tokens at once from hidden states the
+Beam target captures at `dflash_config.target_layer_ids`, then a low-rank
+candidate selector rescores the top-k tokens at each block position against
diff -- vllm/models/beam/amd/model.py
@@ -0,0 +1,371 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Beam model for AMD GPUs."""
+import math
+from collections.abc import Iterable
+from typing import cast
diff -- vllm/models/beam/amd/attention_ops.py
@@ -0,0 +1,251 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/beam/amd/dflash2.py` added +611/-0; `vllm/models/beam/amd/model.py` added +371/-0; `vllm/models/beam/amd/attention_ops.py` added +251/-0; `vllm/models/beam/amd/layernorm.py` added +205/-0; `vllm/models/beam/amd/attention.py` added +202/-0; `vllm/models/beam/amd/moe.py` added +121/-0
  - docs: `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` modified +103/-30
- Risk and verification: Runtime changes concentrate in `vllm/models/beam/amd/dflash2.py`, `vllm/models/beam/amd/model.py`, `vllm/models/beam/amd/attention_ops.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- Link: https://github.com/vllm-project/vllm/pull/65158
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/amd/moe.py`, `vllm/models/beam/nvidia/attention.py`, `vllm/models/beam/nvidia/attention_ops.py`, `vllm/models/beam/nvidia/layernorm.py`, `vllm/models/beam/nvidia/model.py` and 7 files; associated commits `9b9bd049a736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1847 files, +15690/-15306, 84674 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group, touching `scratch_layout, peer_bytes, stage_xq`; `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group, touching `scratch_layout, peer_bytes, stage_xq`; `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/attention.py` modified +53/-53 (106 lines); hunks: -2,28 +2,28; -57,7 +57,7 @@ def cake_workspace_bytes(; symbols: cake_workspace_bytes, reserve_cake_workspace, _counter_buffer, fold_plan, touching `cake_workspace_bytes, reserve_cake_workspace, _counter_buffer`; `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` modified +44/-44 (88 lines); hunks: -1,9 +1,9; -172,15 +172,15 @@ def max_tiles(s):; symbols: max_tiles, inter_lds, few_rows, f32_of, touching `max_tiles, inter_lds, few_rows`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/attention.py` modified +53/-53 (106 lines); hunks: -2,28 +2,28; -57,7 +57,7 @@ def cake_workspace_bytes(; symbols: cake_workspace_bytes, reserve_cake_workspace, _counter_buffer, fold_plan
  - `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` modified +44/-44 (88 lines); hunks: -1,9 +1,9; -172,15 +172,15 @@ def max_tiles(s):; symbols: max_tiles, inter_lds, few_rows, f32_of
  - `vllm/models/deepseek_v41/attention.py` modified +42/-42 (84 lines); hunks: -150,11 +150,11 @@ def _pad_interleaved_q_warmup_inputs(; -172,7 +172,7 @@ def _pad_interleaved_q(q: torch.Tensor, out: torch.Tensor) -...; symbols: _pad_interleaved_q_warmup_inputs, _pad_interleaved_q, _replace_layer_index, _resolve_dsv4_kv_cache_dtype
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -6,10 +6,10 @@
-One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S = ``tokens`` rows,
-E routed experts and top-k (``MoeBuild``: the target's 384 / 6, the DSpark
+One launch a layer and rank, `BLOCKS` x `THREADS`, S = `tokens` rows,
+E routed experts and top-k (`MoeBuild`: the target's 384 / 6, the DSpark
-intermediate width (TP-sharded MoE) and the shared expert's 1/TP (``Dims``).
+intermediate width (TP-sharded MoE) and the shared expert's 1/TP (`Dims`).
diff -- vllm/models/deepseek_v4/amd/mono/stages/moe.py
@@ -4,11 +4,11 @@
-to the reduced output (its TP all-reduce in-kernel, ``allreduce``).
+to the reduced output (its TP all-reduce in-kernel, `allreduce`).
-One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S = ``tokens`` rows,
+One launch a layer and rank, `BLOCKS` x `THREADS`, S = `tokens` rows,
-intermediate width (TP-sharded MoE) and the shared expert's 1/TP (``Dims``).
+intermediate width (TP-sharded MoE) and the shared expert's 1/TP (`Dims`).
diff -- vllm/models/kimi_k3/nvidia/specialized_decode/drafter/attention.py
@@ -2,28 +2,28 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142; `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84; `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/attention.py` modified +53/-53; `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` modified +44/-44; `vllm/models/deepseek_v41/attention.py` modified +42/-42; `vllm/models/minimax_m3/amd/model.py` modified +41/-41
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v4/amd/mono/stages/moe.py`, `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/reflection/Beam-1.0-501B-A23B.yaml`, `vllm/models/beam/__init__.py`, `vllm/models/beam/amd/__init__.py`, `vllm/models/beam/amd/activation.py`, `vllm/models/beam/amd/attention.py` and 28 files; associated commits `1bd28e713bb9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +78/-100, 268 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \; `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm; `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:; `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \.
- Code diff details:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- Key code excerpts:

```diff
diff -- docker/Dockerfile.efa
@@ -1,100 +1,33 @@
-# AWS EFA variant of a vllm-openai image. Adds the EFA userspace stack
-# (libfabric, aws-ofi-nccl, hwloc), the EFA Mooncake wheel (x86_64 only),
-# and DeepEP rebuilt from the amazon-contributing fork for NCCL GIN over EFA.
+# DeepEP for AWS EFA on top of a vllm-openai image: rebuilds DeepEP from the
+# amazon-contributing fork, whose deepep_v2 backend carries EP traffic over EFA
+# through NCCL GIN, and routes NCCL over aws-ofi-nccl. Published as *-efa.
diff -- docker/Dockerfile
@@ -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=
+# AWS EFA userspace (libfabric, aws-ofi-nccl), installed with the KV connectors.
+ARG EFA_INSTALLER_VERSION=1.51.0
+ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c
@@ -1210,6 +1213,8 @@ RUN mv vllm src/vllm
+ARG EFA_INSTALLER_VERSION
+ARG EFA_INSTALLER_SHA256
diff -- docs/contributing/dockerfile/dockerfile.md
@@ -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional source-built Triton
```

- Extracted files (not manually reviewed):
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- Risk and verification: The selected diff files include tests in `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66859 - [MoE] Replace routed-scale bool flags with a RoutedScaleMode enum

- Link: https://github.com/vllm-project/vllm/pull/66859
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/amd/moe.py`, `vllm/models/beam/nvidia/moe.py`; associated commits `c9c36486c3f7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +139/-73, 657 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/transformers/moe.py` modified +11/-5 (16 lines); hunks: -34,6 +34,7; -259,10 +260,14 @@ def recursive_replace(self):; symbols: recursive_replace, _recursive_replace, touching `recursive_replace, _recursive_replace`; `vllm/models/beam/amd/moe.py` modified +6/-2 (8 lines); hunks: -6,7 +6,11; -104,7 +108,7 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/beam/nvidia/moe.py` modified +6/-2 (8 lines); hunks: -5,7 +5,11; -98,7 +102,7 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/model_executor/models/glm4_moe.py` modified +4/-1 (5 lines); hunks: -44,6 +44,7; -195,7 +196,9 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/transformers/moe.py` modified +11/-5 (16 lines); hunks: -34,6 +34,7; -259,10 +260,14 @@ def recursive_replace(self):; symbols: recursive_replace, _recursive_replace
  - `vllm/models/beam/amd/moe.py` modified +6/-2 (8 lines); hunks: -6,7 +6,11; -104,7 +108,7 @@ def __init__(; symbols: __init__
  - `vllm/models/beam/nvidia/moe.py` modified +6/-2 (8 lines); hunks: -5,7 +5,11; -98,7 +102,7 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/glm4_moe.py` modified +4/-1 (5 lines); hunks: -44,6 +44,7; -195,7 +196,9 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/transformers/moe.py
@@ -34,6 +34,7 @@
+    RoutedScaleMode,
@@ -259,10 +260,14 @@ def recursive_replace(self):
-        apply_routed_scale_to_output = not rocm_aiter_ops.is_fused_moe_enabled()
+        routed_scale_mode = (
+            RoutedScaleMode.ROUTER
+            if rocm_aiter_ops.is_fused_moe_enabled()
diff -- vllm/models/beam/amd/moe.py
@@ -6,7 +6,11 @@
-from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
+from vllm.model_executor.layers.fused_moe import (
+    FusedMoEFactory,
+    GateLinear,
+    RoutedScaleMode,
+)
diff -- vllm/models/beam/nvidia/moe.py
@@ -5,7 +5,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/transformers/moe.py` modified +11/-5; `vllm/models/beam/amd/moe.py` modified +6/-2; `vllm/models/beam/nvidia/moe.py` modified +6/-2; `vllm/model_executor/models/glm4_moe.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/transformers/moe.py`, `vllm/models/beam/amd/moe.py`, `vllm/models/beam/nvidia/moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66156 - [Frontend] Accept `reasoning_content` and `join` in response templates

- Link: https://github.com/vllm-project/vllm/pull/66156
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/parser/beam.py`; associated commits `669d308d6088`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +262/-30, 459 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/parser/beam.py` modified +4/-4 (8 lines); hunks: -24,7 +24,7; -83,7 +83,7 @@ def unified_parser_cls(cls) -> type[ResponseTemplateParser]:; symbols: unified_parser_cls, reasoning_start_str, _template_tag, touching `unified_parser_cls, reasoning_start_str, _template_tag`.
- Code diff details:
  - `vllm/parser/beam.py` modified +4/-4 (8 lines); hunks: -24,7 +24,7; -83,7 +83,7 @@ def unified_parser_cls(cls) -> type[ResponseTemplateParser]:; symbols: unified_parser_cls, reasoning_start_str, _template_tag
- Key code excerpts:

```diff
diff -- vllm/parser/beam.py
@@ -24,7 +24,7 @@
-    THINKING_FIELD,
+    REASONING_FIELD,
@@ -83,7 +83,7 @@ def unified_parser_cls(cls) -> type[ResponseTemplateParser]:
-        thinking = self.response_template.fields.get(THINKING_FIELD)
+        thinking = self.response_template.fields.get(REASONING_FIELD)
@@ -211,7 +211,7 @@ def _template_tag(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/parser/beam.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `vllm/parser/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70814 - [Recipe] Beam 1.0: add Iris Cyber Probe and Content Guard

- Link: https://github.com/vllm-project/vllm/pull/70814
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/reflection/Beam-1.0-501B-A23B.yaml`; associated commits `054cc07d2a3a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +257/-17, 338 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` modified +257/-17 (274 lines); hunks: -4,7 +4,7 @@ meta:; -24,15 +24,16 @@ model:.
- Code diff details:
  - `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` modified +257/-17 (274 lines); hunks: -4,7 +4,7 @@ meta:; -24,15 +24,16 @@ model:
- Key code excerpts:

```diff
diff -- recipes/models/reflection/Beam-1.0-501B-A23B.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-10-23
+  date_updated: 2026-11-30
@@ -24,15 +24,16 @@ model:
-  # a vLLM wheel. The NVIDIA tag is the published CUDA build; the AMD build
-  # lives in the ROCm nightly image (vllm-project/vllm#62057). Restore the pip
+  # a vLLM wheel. The NVIDIA tag is the published CUDA build, which also
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` modified +257/-17
- Risk and verification: The matched documentation or recipe is in `recipes/models/reflection/Beam-1.0-501B-A23B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #65764 - [Model] Add LoRA support for Reflection Beam

- Link: https://github.com/vllm-project/vllm/pull/65764
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/amd/model.py`, `vllm/models/beam/nvidia/attention.py`, `vllm/models/beam/nvidia/model.py`; associated commits `109f1c4a5137`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +81/-16, 211 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/beam/nvidia/attention.py` modified +12/-2 (14 lines); hunks: -49,6 +49,7 @@ def __init__(; -147,10 +148,19 @@ def __init__(; symbols: __init__, warmup_projection, process_weights_after_loading, touching `__init__, warmup_projection, process_weights_after_loading`; `vllm/models/beam/nvidia/model.py` modified +4/-6 (10 lines); hunks: -34,6 +34,7; -96,6 +97,7 @@ def __init__(; symbols: __init__, BeamForCausalLM, process_weights_after_loading, touching `__init__, BeamForCausalLM, process_weights_after_loading`; `vllm/models/beam/amd/model.py` modified +3/-1 (4 lines); hunks: -21,6 +21,7; -255,8 +256,9 @@ class BeamForCausalLM(; symbols: BeamForCausalLM, touching `BeamForCausalLM`.
- Code diff details:
  - `vllm/models/beam/nvidia/attention.py` modified +12/-2 (14 lines); hunks: -49,6 +49,7 @@ def __init__(; -147,10 +148,19 @@ def __init__(; symbols: __init__, warmup_projection, process_weights_after_loading
  - `vllm/models/beam/nvidia/model.py` modified +4/-6 (10 lines); hunks: -34,6 +34,7; -96,6 +97,7 @@ def __init__(; symbols: __init__, BeamForCausalLM, process_weights_after_loading
  - `vllm/models/beam/amd/model.py` modified +3/-1 (4 lines); hunks: -21,6 +21,7; -255,8 +256,9 @@ class BeamForCausalLM(; symbols: BeamForCausalLM
- Key code excerpts:

```diff
diff -- vllm/models/beam/nvidia/attention.py
@@ -49,6 +49,7 @@ def __init__(
+        lora_enabled: bool = False,
@@ -147,10 +148,19 @@ def __init__(
+        self.lora_enabled = lora_enabled
-    def warmup_projection(self) -> None:
-        if not self.merged_qkv_gate:
+    def process_weights_after_loading(self) -> None:
diff -- vllm/models/beam/nvidia/model.py
@@ -34,6 +34,7 @@
+    SupportsLoRA,
@@ -96,6 +97,7 @@ def __init__(
+            lora_enabled=vllm_config.lora_config is not None,
@@ -343,8 +345,9 @@ class BeamForCausalLM(
+    SupportsLoRA,
-    """Beam causal LM. LoRA support is deferred to a follow-up change."""
diff -- vllm/models/beam/amd/model.py
@@ -21,6 +21,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/beam/nvidia/attention.py` modified +12/-2; `vllm/models/beam/nvidia/model.py` modified +4/-6; `vllm/models/beam/amd/model.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/beam/nvidia/attention.py`, `vllm/models/beam/nvidia/model.py`, `vllm/models/beam/amd/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72349 - [Perf][Spec Decode] Qwen3 DFlash/DSpark draft: fuse QK-norm/RoPE/KV writes

- Link: https://github.com/vllm-project/vllm/pull/72349
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/nvidia/dflash2.py`; associated commits `a4eb68bdcf3a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +263/-87, 468 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/beam/nvidia/dflash2.py` modified +8/-84 (92 lines); hunks: -45,6 +45,7; -363,9 +364,7 @@ def __init__(; symbols: __init__, precompute_and_store_context_kv, _store_fused_context_kv, forward, touching `__init__, precompute_and_store_context_kv, _store_fused_context_kv`; `tests/v1/spec_decode/test_dflash2.py` modified +2/-2 (4 lines); hunks: -142,7 +142,7 @@ def test_grouped_conv_triton_matches_reference(; -189,7 +189,7 @@ def test_beam_fused_context_kv(rows, heads):; symbols: test_grouped_conv_triton_matches_reference, test_beam_fused_context_kv, test_beam_fp8_context_cache_matches_backend_and_replays, touching `test_grouped_conv_triton_matches_reference, test_beam_fused_context_kv, test_beam_fp8_context_cache_matches_backend_and_replays`.
- Code diff details:
  - `vllm/models/beam/nvidia/dflash2.py` modified +8/-84 (92 lines); hunks: -45,6 +45,7; -363,9 +364,7 @@ def __init__(; symbols: __init__, precompute_and_store_context_kv, _store_fused_context_kv, forward
  - `tests/v1/spec_decode/test_dflash2.py` modified +2/-2 (4 lines); hunks: -142,7 +142,7 @@ def test_grouped_conv_triton_matches_reference(; -189,7 +189,7 @@ def test_beam_fused_context_kv(rows, heads):; symbols: test_grouped_conv_triton_matches_reference, test_beam_fused_context_kv, test_beam_fp8_context_cache_matches_backend_and_replays
- Key code excerpts:

```diff
diff -- vllm/models/beam/nvidia/dflash2.py
@@ -45,6 +45,7 @@
+from vllm.models.common.ops.draft_context_kv import ContextKVWriter
@@ -363,9 +364,7 @@ def __init__(
-        self._context_cache_ptrs: torch.Tensor | None = None
-        self._context_scale_ptrs: torch.Tensor | None = None
-        self._context_cache_addresses: tuple[int, ...] | None = None
+        self._context_kv_writer = ContextKVWriter()
diff -- tests/v1/spec_decode/test_dflash2.py
@@ -142,7 +142,7 @@ def test_grouped_conv_triton_matches_reference(
-    from vllm.models.beam.nvidia.dflash2_context_ops import store_context_kv
+    from vllm.models.common.ops.draft_context_kv import store_context_kv
@@ -189,7 +189,7 @@ def test_beam_fused_context_kv(rows, heads):
-    from vllm.models.beam.nvidia.dflash2_context_ops import store_context_kv
+    from vllm.models.common.ops.draft_context_kv import store_context_kv
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/beam/nvidia/dflash2.py` modified +8/-84
  - tests: `tests/v1/spec_decode/test_dflash2.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/v1/spec_decode/test_dflash2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72438 - [Frontend][Rust Frontend] No default engine startup deadline

- Link: https://github.com/vllm-project/vllm/pull/72438
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/reflection/Beam-1.0-501B-A23B.yaml`; associated commits `8b5120ff50d4`
- Generated inventory (not a manual audit): GitHub files API, 28 files, +200/-106, 721 patch lines available.

- `recipes/models/reflection/Beam-1.0-501B-A23B.yaml` modified +3/-3 (6 lines); hunks: -48,7 +48,7 @@ model:; -370,8 +370,8 @@ guide: |
- `vllm/v1/engine/core_client.py` modified +9/-4 (13 lines); hunks: -801,17 +801,22 @@ def __init__(; symbols: __init__
- `vllm/v1/utils.py` modified +3/-4 (7 lines); hunks: -308,6 +308,7 @@ def shutdown(self, timeout: float | None = None) -> None:; -382,10 +383,8 @@ def rust_frontend_args(; symbols: shutdown, rust_frontend_args
- `vllm/envs.py` modified +2/-1 (3 lines); hunks: -845,7 +845,8 @@ def _resolve_rust_cli_path() -> str | None:; symbols: _resolve_rust_cli_path

```diff
diff -- recipes/models/reflection/Beam-1.0-501B-A23B.yaml
@@ -48,7 +48,7 @@ model:
-    # kernels, close to the 600 s default engine-ready timeout.
+    # kernels; allow up to an hour.
@@ -370,8 +370,8 @@ guide: |
-  kernel. That is close to vLLM's default 600 s engine-ready timeout, so the
-  generated command sets `VLLM_ENGINE_READY_TIMEOUT_S=3600`.
+  kernel, so the generated command allows up to an hour with
diff -- vllm/v1/engine/core_client.py
@@ -801,17 +801,22 @@ def __init__(
+            # There is no deadline unless one is set explicitly: the launcher
+            # already aborts startup if a local engine exits.
+            ready_timeout_ms = (
+                envs.VLLM_ENGINE_READY_TIMEOUT_S * 1000
+                if envs.is_set("VLLM_ENGINE_READY_TIMEOUT_S")
+                else None
diff -- vllm/v1/utils.py
@@ -308,6 +308,7 @@ def shutdown(self, timeout: float | None = None) -> None:
```

### PR #72734 - [Bugfix][Model] Pin Beam Triton reduction configs under VLLM_BATCH_INVARIANT=1

- Link: https://github.com/vllm-project/vllm/pull/72734
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/beam/amd/attention_ops.py`, `vllm/models/beam/amd/dflash2_conv_ops.py`, `vllm/models/beam/nvidia/attention_ops.py`, `vllm/models/beam/nvidia/dflash2_conv_ops.py`; associated commits `21ff1f03fb66`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +14/-4, 74 patch lines available.

- `vllm/models/beam/amd/dflash2_conv_ops.py` modified +5/-1 (6 lines); hunks: -3,6 +3,7; -74,7 +75,10 @@ def conv_residual_norm(; symbols: conv_residual_norm
- `vllm/models/beam/nvidia/dflash2_conv_ops.py` modified +5/-1 (6 lines); hunks: -3,6 +3,7; -68,7 +69,10 @@ def conv_residual_norm(; symbols: conv_residual_norm
- `vllm/models/beam/amd/attention_ops.py` modified +2/-1 (3 lines); hunks: -4,6 +4,7; -208,7 +209,7 @@ def beam_qk_norm_rope(; symbols: beam_qk_norm_rope
- `vllm/models/beam/nvidia/attention_ops.py` modified +2/-1 (3 lines); hunks: -4,6 +4,7; -207,7 +208,7 @@ def beam_qk_norm_rope(; symbols: beam_qk_norm_rope

```diff
diff -- vllm/models/beam/amd/dflash2_conv_ops.py
@@ -3,6 +3,7 @@
+import vllm.envs as envs
@@ -74,7 +75,10 @@ def conv_residual_norm(
-        num_warps = 16 if rows <= 256 else (8 if rows < 4096 else 4)
+        if envs.VLLM_BATCH_INVARIANT:
+            num_warps = 8
+        else:
diff -- vllm/models/beam/nvidia/dflash2_conv_ops.py
@@ -3,6 +3,7 @@
+import vllm.envs as envs
@@ -68,7 +69,10 @@ def conv_residual_norm(
-        num_warps = 16 if rows <= 256 else (8 if rows < 4096 else 4)
+        if envs.VLLM_BATCH_INVARIANT:
+            num_warps = 8
+        else:
diff -- vllm/models/beam/amd/attention_ops.py
@@ -4,6 +4,7 @@
```

### PR #73973 - [Bugfix][Frontend] Fix Beam parser crash on named custom tool choice

- Link: https://github.com/vllm-project/vllm/pull/73973
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/parser/beam.py`; associated commits `3b733a573310`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +20/-2, 43 patch lines available.

- `vllm/parser/beam.py` modified +2/-2 (4 lines); hunks: -7,7 +7,7; -50,7 +50,7; symbols: _named_tool

```diff
diff -- vllm/parser/beam.py
@@ -7,7 +7,7 @@
-from openai.types.responses import ToolChoiceFunction
+from openai.types.responses import ToolChoiceCustom, ToolChoiceFunction
@@ -50,7 +50,7 @@
-    if isinstance(choice, ToolChoiceFunction):
+    if isinstance(choice, (ToolChoiceFunction, ToolChoiceCustom)):
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
