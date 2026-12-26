# vLLM Muse Glimmer Model PR Optimization History

## PR #68021 on B300

On December 7, 2026, we used one NVIDIA B300 SXM6 AC and PyTorch 2.14.1+cu130 to run the original `_get_pos_emb_layout` and `_get_pos_emb` with a seeded 32 × 32 × 8 position table. For 6 × 10, 22 × 286 and 96 × 170 output grids, the CUDA gather, weighting and sum agreed with an independent CPU FP64 `grid_sample` oracle within 8.40 × 10⁻⁶ for FP64 tables and 8.50 × 10⁻⁶ for FP32 tables (absolute tolerance 5 × 10⁻⁵). Under identical inputs the PR parent produced maximum errors of 2.73–5.16 on the rectangular grids. Both revisions matched exactly on the 32 × 32 square control. The tested scope was positional interpolation with synthetic weights. [Pinned serving method](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/model_executor/models/muse_glimmer.py#L553) · [Upstream trainer-reference test](https://github.com/vllm-project/vllm/blob/88456c78cedb8a7c5c32f6d33013ff41f299e2e9/tests/models/multimodal/generation/test_muse_vision_encoders.py#L107)

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `examples/tool_chat_template_muse_glimmer.jinja` | [#51655](https://github.com/vllm-project/vllm/pull/51655) |
| `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` | [#75897](https://github.com/vllm-project/vllm/pull/75897), [#75925](https://github.com/vllm-project/vllm/pull/75925), [#75957](https://github.com/vllm-project/vllm/pull/75957), [#77283](https://github.com/vllm-project/vllm/pull/77283) |
| `recipes/models/meta-models/Muse-Glimmer-30B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302) |
| `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py` | [#61448](https://github.com/vllm-project/vllm/pull/61448), [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py` | [#73017](https://github.com/vllm-project/vllm/pull/73017) |
| `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py` | [#73017](https://github.com/vllm-project/vllm/pull/73017) |
| `tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py` | [#76657](https://github.com/vllm-project/vllm/pull/76657), [#77528](https://github.com/vllm-project/vllm/pull/77528) |
| `tests/models/multimodal/processing/test_muse_glimmer.py` | [#67111](https://github.com/vllm-project/vllm/pull/67111), [#76016](https://github.com/vllm-project/vllm/pull/76016) |
| `tests/models/muse_glimmer/test_amd_nvfp4.py` | [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `tests/models/muse_glimmer/test_decoder.py` | [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `tests/models/muse_glimmer/test_decoder_kernels.py` | [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py` | [#61448](https://github.com/vllm-project/vllm/pull/61448), [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` | [#61448](https://github.com/vllm-project/vllm/pull/61448), [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `vllm/models/muse_glimmer/__init__.py` | [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `vllm/models/muse_glimmer/amd/__init__.py` | [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `vllm/models/muse_glimmer/amd/nvfp4.py` | [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `vllm/models/muse_glimmer/common/__init__.py` | [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `vllm/models/muse_glimmer/common/kernels.py` | [#76086](https://github.com/vllm-project/vllm/pull/76086) |
| `vllm/models/muse_glimmer/common/model.py` | [#76016](https://github.com/vllm-project/vllm/pull/76016), [#76086](https://github.com/vllm-project/vllm/pull/76086), [#76657](https://github.com/vllm-project/vllm/pull/76657) |
| `vllm/reasoning/muse_glimmer_reasoning_parser.py` | [#51655](https://github.com/vllm-project/vllm/pull/51655), [#54492](https://github.com/vllm-project/vllm/pull/54492), [#62207](https://github.com/vllm-project/vllm/pull/62207) |
| `vllm/tool_parsers/muse_glimmer_tool_parser.py` | [#51655](https://github.com/vllm-project/vllm/pull/51655), [#54492](https://github.com/vllm-project/vllm/pull/54492), [#57322](https://github.com/vllm-project/vllm/pull/57322), [#60522](https://github.com/vllm-project/vllm/pull/60522), [#62207](https://github.com/vllm-project/vllm/pull/62207), [#75696](https://github.com/vllm-project/vllm/pull/75696) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 18
- Extra PRs preserved from existing docs: 20
- Total PRs in this document: 38
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-08-14 | [#51655](https://github.com/vllm-project/vllm/pull/51655) | merged | Add Muse Glimmer model support | `vllm/model_executor/models/muse_glimmer.py`, `vllm/transformers_utils/processors/muse_glimmer.py`, `vllm/tool_parsers/muse_glimmer_tool_parser.py` |
| 2026-08-19 | [#52827](https://github.com/vllm-project/vllm/pull/52827) | merged | [MM] Keep more metadata tensors on CPU | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-08-21 | [#53093](https://github.com/vllm-project/vllm/pull/53093) | merged | [MM] Remove text components from ProcessorInputs | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-08-22 | [#53275](https://github.com/vllm-project/vllm/pull/53275) | merged | [MM] Simplify _apply_hf_processor_main | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-08-23 | [#53372](https://github.com/vllm-project/vllm/pull/53372) | merged | [MM] Simplify prompt updates: replace `PromptSeq` with `list[int]` | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-08-24 | [#53513](https://github.com/vllm-project/vllm/pull/53513) | merged | [Bugfix][LoRA] Add multimodal module mapping for Muse-Glimmer | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-08-31 | [#54492](https://github.com/vllm-project/vllm/pull/54492) | merged | [Frontend] Move engine/protocol.py out openai folder | `vllm/tool_parsers/muse_glimmer_tool_parser.py`, `vllm/reasoning/muse_glimmer_reasoning_parser.py` |
| 2026-09-01 | [#54262](https://github.com/vllm-project/vllm/pull/54262) | merged | [Mypy] Fix typing for M models | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-09-16 | [#52136](https://github.com/vllm-project/vllm/pull/52136) | merged | [Docs] Add `pydocstyle` to the `ruff` rules | `vllm/model_executor/models/muse_glimmer.py`, `tests/tool_use/test_muse_glimmer.py` |
| 2026-09-16 | [#53610](https://github.com/vllm-project/vllm/pull/53610) | merged | [MM] Further cleanup _apply_hf_processor_main | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-09-16 | [#57212](https://github.com/vllm-project/vllm/pull/57212) | merged | [CI] Ignore ruff D209, rejoin the docstrings it split, and silence incompatible-rule warnings | `vllm/model_executor/models/muse_glimmer.py`, `tests/tool_use/test_muse_glimmer.py` |
| 2026-09-18 | [#57576](https://github.com/vllm-project/vllm/pull/57576) | merged | [Multimodal] Type dummy options per modality | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-09-29 | [#51043](https://github.com/vllm-project/vllm/pull/51043) | merged | [MyPy][2/N] Fix mypy errors in small tests/ dirs | `tests/tool_use/test_muse_glimmer.py` |
| 2026-10-10 | [#60522](https://github.com/vllm-project/vllm/pull/60522) | merged | [Misc] mv chat_utils.py to renderers. | `vllm/tool_parsers/muse_glimmer_tool_parser.py` |
| 2026-10-12 | [#57322](https://github.com/vllm-project/vllm/pull/57322) | merged | [Frontend] Support CustomToolCall in the non-Harmony Responses API | `vllm/tool_parsers/muse_glimmer_tool_parser.py`, `tests/tool_use/test_muse_glimmer.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/meta-models/Muse-Glimmer-30B.yaml` |
| 2026-10-19 | [#62207](https://github.com/vllm-project/vllm/pull/62207) | merged | [Frontend] Add Muse Spark Open reasoning and tool parsers | `vllm/tool_parsers/muse_glimmer_tool_parser.py`, `vllm/reasoning/muse_glimmer_reasoning_parser.py`, `tests/tool_use/test_muse_glimmer.py` |
| 2026-10-20 | [#60823](https://github.com/vllm-project/vllm/pull/60823) | merged | [Chore] Port more vendored configs and processors to upstream Transformers | `vllm/transformers_utils/processors/muse_glimmer.py`, `vllm/model_executor/models/muse_glimmer.py`, `vllm/transformers_utils/configs/muse_glimmer.py` |
| 2026-11-02 | [#64920](https://github.com/vllm-project/vllm/pull/64920) | merged | [Model] Muse Glimmer: reuse in-tree RMSNorm / GemmaRMSNorm | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-11-06 | [#61448](https://github.com/vllm-project/vllm/pull/61448) | merged | [ROCm][Model] Add fusions for Muse Glimmer for AMD backend | `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py`, `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py`, `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/model_executor/models/muse_glimmer.py`, `tests/tool_use/test_muse_glimmer.py`, `tests/tool_use/test_muse_glimmer_parse_delta.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-12 | [#66608](https://github.com/vllm-project/vllm/pull/66608) | merged | [Bugfix][Multimodal] Pass only the video count to get_num_frames_with_most_features | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-11-13 | [#64822](https://github.com/vllm-project/vllm/pull/64822) | merged | [Perf][Model] Muse vision encoders: no GPU CPU syncs, build Glimmer's vision prep once per call | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-11-17 | [#68021](https://github.com/vllm-project/vllm/pull/68021) | merged | [Bugfix] Muse Glimmer: fix vision embedding order | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-11-26 | [#67972](https://github.com/vllm-project/vllm/pull/67972) | merged | [Bugfix][Tool Parser][Rust Frontend] Muse: map ` . ` back to a registered bare tool | `tests/tool_use/test_muse_glimmer.py`, `vllm/tool_parsers/muse_tool_parser.py` |
| 2026-12-03 | [#70858](https://github.com/vllm-project/vllm/pull/70858) | merged | [CI] Add pre-commit dead code check using unref | `vllm/model_executor/models/muse_glimmer.py` |
| 2026-12-11 | [#73017](https://github.com/vllm-project/vllm/pull/73017) | merged | [CI] Run the API server tests on both frontends from `tests/entrypoints/e2e` | `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py`, `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py`, `.buildkite/test_areas/entrypoints.yaml` |
| 2026-12-14 | [#67111](https://github.com/vllm-project/vllm/pull/67111) | merged | [Bugfix][Multimodal] Size multimodal profiling from the processor's effective kwargs | `tests/models/multimodal/processing/test_muse_glimmer.py`, `vllm/model_executor/models/qwen2_vl.py`, `vllm/model_executor/models/muse_glimmer.py` |
| 2026-12-19 | [#75897](https://github.com/vllm-project/vllm/pull/75897) | merged | [Recipe] Add meta-models/Muse-Glimmer-1.5-30B | `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` |
| 2026-12-20 | [#75925](https://github.com/vllm-project/vllm/pull/75925) | merged | [Recipe] Add RTX 5090 / RTX Pro 6000 and default DGX Spark to NVFP4 for Muse-Glimmer-1.5-30B | `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` |
| 2026-12-20 | [#75957](https://github.com/vllm-project/vllm/pull/75957) | merged | [Recipe] Add RTX 4090 to NVFP4 for Muse-Glimmer-1.5-30B | `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` |
| 2026-12-21 | [#75696](https://github.com/vllm-project/vllm/pull/75696) | merged | [Model] Add Muse Glimmer 1.5 support | `vllm/tool_parsers/muse_glimmer_tool_parser.py` |
| 2026-12-23 | [#76086](https://github.com/vllm-project/vllm/pull/76086) | merged | [Perf][Model] Optimize the Muse Glimmer 1.5 decoder and enable NVFP4 on MI355X | `vllm/models/muse_glimmer/amd/nvfp4.py`, `vllm/models/muse_glimmer/common/model.py`, `vllm/models/muse_glimmer/common/kernels.py` |
| 2026-12-23 | [#76016](https://github.com/vllm-project/vllm/pull/76016) | merged | [Bugfix][EPD] Declare embedding fields for Muse Glimmer | `vllm/models/muse_glimmer/common/model.py`, `tests/models/multimodal/processing/test_muse_glimmer.py` |
| 2026-12-24 | [#77283](https://github.com/vllm-project/vllm/pull/77283) | merged | [Recipe][ROCm] Muse Glimmer 1.5: use AITER attention on AMD | `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` |
| 2026-12-24 | [#76657](https://github.com/vllm-project/vllm/pull/76657) | merged | [MM] Support mm_device_do_normalize for Muse Glimmer | `tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py`, `vllm/models/muse_glimmer/common/model.py` |
| 2026-12-24 | [#77528](https://github.com/vllm-project/vllm/pull/77528) | merged | [Bugfix][CI] Pin Muse-Glimmer PPL reference per platform | `tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py`, `.buildkite/test_areas/models_multimodal.yaml` |

## Per-PR Diff Audit Cards

### PR #51655 - Add Muse Glimmer model support

- Link: https://github.com/vllm-project/vllm/pull/51655
- Status/date: merged / 2026-08-14
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_muse_glimmer.jinja`, `tests/tool_use/test_muse_glimmer.py`, `tests/tool_use/test_muse_glimmer_parse_delta.py`, `vllm/model_executor/models/muse_glimmer.py`, `vllm/reasoning/muse_glimmer_reasoning_parser.py` and 6 files; associated commits `6adad0876758`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +4333/-16, 4534 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` added +1649/-0 (1649 lines); hunks: -0,0 +1,1649; symbols: _text_config, _vision_config, _muse_glimmer_has_vision, MuseGlimmerImagePixelInputs, touching `_text_config, _vision_config, _muse_glimmer_has_vision`; `vllm/transformers_utils/processors/muse_glimmer.py` added +582/-0 (582 lines); hunks: -0,0 +1,582; symbols: _grid_size, MuseGlimmerImageProcessor, __init__, _to_norm_tensor, touching `_grid_size, MuseGlimmerImageProcessor, __init__`; `vllm/tool_parsers/muse_glimmer_tool_parser.py` added +501/-0 (501 lines); hunks: -0,0 +1,501; symbols: _decode_value, _iter_messages, _trailing_partial_marker_len, _safe_open_body, touching `_decode_value, _iter_messages, _trailing_partial_marker_len`; `vllm/transformers_utils/configs/muse_glimmer.py` added +389/-0 (389 lines); hunks: -0,0 +1,389; symbols: _default_no_rope_layers, MuseGlimmerTextConfig, __init__, MuseGlimmerVisionConfig, touching `_default_no_rope_layers, MuseGlimmerTextConfig, __init__`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` added +1649/-0 (1649 lines); hunks: -0,0 +1,1649; symbols: _text_config, _vision_config, _muse_glimmer_has_vision, MuseGlimmerImagePixelInputs
  - `vllm/transformers_utils/processors/muse_glimmer.py` added +582/-0 (582 lines); hunks: -0,0 +1,582; symbols: _grid_size, MuseGlimmerImageProcessor, __init__, _to_norm_tensor
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` added +501/-0 (501 lines); hunks: -0,0 +1,501; symbols: _decode_value, _iter_messages, _trailing_partial_marker_len, _safe_open_body
  - `vllm/transformers_utils/configs/muse_glimmer.py` added +389/-0 (389 lines); hunks: -0,0 +1,389; symbols: _default_no_rope_layers, MuseGlimmerTextConfig, __init__, MuseGlimmerVisionConfig
  - `vllm/reasoning/muse_glimmer_reasoning_parser.py` added +327/-0 (327 lines); hunks: -0,0 +1,327; symbols: _current_assistant_turn, _trim_open_body, MuseGlimmerReasoningParser, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -0,0 +1,1649 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only MuseGlimmer multimodal model for vLLM.
+Native port of the MuseGlimmer text decoder (``MuseGlimmerForCausalLM``). The text
+stack is a Gemma2 derivative with the
+following MuseGlimmer-specific deltas, each of which is handled explicitly here:
diff -- vllm/transformers_utils/processors/muse_glimmer.py
@@ -0,0 +1,582 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""HuggingFace processor for the MuseGlimmer multimodal model (text + image + video).
+This packages MuseGlimmer's vision preprocessing and token-span expansion the standard
+HF way, so you can do:
+    processor = AutoProcessor.from_pretrained(hf_dir, trust_remote_code=True)
diff -- vllm/tool_parsers/muse_glimmer_tool_parser.py
@@ -0,0 +1,501 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` added +1649/-0; `vllm/transformers_utils/processors/muse_glimmer.py` added +582/-0; `vllm/tool_parsers/muse_glimmer_tool_parser.py` added +501/-0; `vllm/transformers_utils/configs/muse_glimmer.py` added +389/-0; `vllm/reasoning/muse_glimmer_reasoning_parser.py` added +327/-0
  - tests: `tests/tool_use/test_muse_glimmer.py` added +386/-0; `tests/tool_use/test_muse_glimmer_parse_delta.py` added +187/-0
  - docs: `examples/tool_chat_template_muse_glimmer.jinja` added +1/-0
- Risk and verification: The selected diff files include tests in `tests/tool_use/test_muse_glimmer.py`, `tests/tool_use/test_muse_glimmer_parse_delta.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52827 - [MM] Keep more metadata tensors on CPU

- Link: https://github.com/vllm-project/vllm/pull/52827
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `deeeae75d0e4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +148/-83, 592 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +6/-2 (8 lines); hunks: -378,12 +378,16 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config, touching `_get_mm_fields_config`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +6/-2 (8 lines); hunks: -378,12 +378,16 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -378,12 +378,16 @@ def _get_mm_fields_config(
-                image_feature_sizes=MultiModalFieldConfig.batched("image"),
+                image_feature_sizes=MultiModalFieldConfig.batched(
+                    "image", keep_on_cpu=True
+                ),
-                video_feature_sizes=MultiModalFieldConfig.batched("video"),
+                video_feature_sizes=MultiModalFieldConfig.batched(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53093 - [MM] Remove text components from ProcessorInputs

- Link: https://github.com/vllm-project/vllm/pull/53093
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `b00f475f09b7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 92 files, +220/-806, 2780 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +0/-13 (13 lines); hunks: -262,23 +262,11 @@ def get_dummy_mm_data(; -366,7 +354,6 @@ def _call_hf_processor(; symbols: get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _apply_hf_processor_text_only, _call_hf_processor, touching `get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _apply_hf_processor_text_only`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +0/-13 (13 lines); hunks: -262,23 +262,11 @@ def get_dummy_mm_data(; -366,7 +354,6 @@ def _call_hf_processor(; symbols: get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _apply_hf_processor_text_only, _call_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -262,23 +262,11 @@ def get_dummy_mm_data(
-    def _apply_hf_processor_text_only(
-        self,
-        prompt_text: str,
-        tokenization_kwargs: Mapping[str, object],
-    ) -> list[int]:
-        tokenizer = self.info.get_tokenizer()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +0/-13
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53275 - [MM] Simplify _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53275
- Status/date: merged / 2026-08-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `0b19ebcacd0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 90 files, +1810/-1668, 5614 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +15/-7 (22 lines); hunks: -262,21 +262,27 @@ def get_dummy_mm_data(; -354,7 +360,9 @@ def _call_hf_processor(; symbols: get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _call_hf_processor, _apply_hf_processor_main, touching `get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _call_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +15/-7 (22 lines); hunks: -262,21 +262,27 @@ def get_dummy_mm_data(; -354,7 +360,9 @@ def _call_hf_processor(; symbols: get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _call_hf_processor, _apply_hf_processor_main
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -262,21 +262,27 @@ def get_dummy_mm_data(
-    def _call_hf_processor(
+    def _apply_hf_processor_main(
-        prompt: str,
-        mm_data: Mapping[str, object],
-        mm_kwargs: Mapping[str, object],
+        mm_items: MultiModalDataItems,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +15/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53372 - [MM] Simplify prompt updates: replace `PromptSeq` with `list[int]`

- Link: https://github.com/vllm-project/vllm/pull/53372
- Status/date: merged / 2026-08-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `ebcd60646741`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +830/-854, 3481 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +2/-2 (4 lines); hunks: -407,7 +407,7 @@ def _get_prompt_updates(; -417,7 +417,7 @@ def image_replacement(item_idx: int) -> PromptUpdateDetails[...; symbols: _get_prompt_updates, image_replacement, video_replacement, touching `_get_prompt_updates, image_replacement, video_replacement`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +2/-2 (4 lines); hunks: -407,7 +407,7 @@ def _get_prompt_updates(; -417,7 +417,7 @@ def image_replacement(item_idx: int) -> PromptUpdateDetails[...; symbols: _get_prompt_updates, image_replacement, video_replacement
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -407,7 +407,7 @@ def _get_prompt_updates(
-        def image_replacement(item_idx: int) -> PromptUpdateDetails[list[int]]:
+        def image_replacement(item_idx: int) -> PromptUpdateDetails:
@@ -417,7 +417,7 @@ def image_replacement(item_idx: int) -> PromptUpdateDetails[list[int]]:
-        def video_replacement(item_idx: int) -> PromptUpdateDetails[list[int]]:
+        def video_replacement(item_idx: int) -> PromptUpdateDetails:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53513 - [Bugfix][LoRA] Add multimodal module mapping for Muse-Glimmer

- Link: https://github.com/vllm-project/vllm/pull/53513
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `8c2bbe00d58a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +11/-0, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +11/-0 (11 lines); hunks: -69,6 +69,7; -1646,3 +1647,13 @@ def compute_logits(self, hidden_states: torch.Tensor) ->...; symbols: compute_logits, load_weights, get_mm_mapping, touching `compute_logits, load_weights, get_mm_mapping`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +11/-0 (11 lines); hunks: -69,6 +69,7; -1646,3 +1647,13 @@ def compute_logits(self, hidden_states: torch.Tensor) ->...; symbols: compute_logits, load_weights, get_mm_mapping
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -69,6 +69,7 @@
+from vllm.model_executor.models.module_mapping import MultiModelKeys
@@ -1646,3 +1647,13 @@ def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
+    def get_mm_mapping(self) -> MultiModelKeys:
+        """
+        Get the module prefix in multimodal models
+        """
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +11/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54492 - [Frontend] Move engine/protocol.py out openai folder

- Link: https://github.com/vllm-project/vllm/pull/54492
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/reasoning/muse_glimmer_reasoning_parser.py`, `vllm/tool_parsers/muse_glimmer_tool_parser.py`; associated commits `eeb549a74dbf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 194 files, +550/-585, 3199 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +5/-5 (10 lines); hunks: -42,18 +42,18; `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -19,8 +19,8.
- Code diff details:
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +5/-5 (10 lines); hunks: -42,18 +42,18
  - `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -19,8 +19,8
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/muse_glimmer_tool_parser.py
@@ -42,18 +42,18 @@
-from vllm.entrypoints.openai.chat_completion.protocol import (
-    ChatCompletionNamedToolChoiceParam,
-    ChatCompletionRequest,
-)
-from vllm.entrypoints.openai.engine.protocol import (
+from vllm.entrypoints.generate.base.protocol import (
diff -- vllm/reasoning/muse_glimmer_reasoning_parser.py
@@ -19,8 +19,8 @@
+from vllm.entrypoints.generate.base.protocol import DeltaMessage
-from vllm.entrypoints.openai.engine.protocol import DeltaMessage
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +5/-5; `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/muse_glimmer_tool_parser.py`, `vllm/reasoning/muse_glimmer_reasoning_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54262 - [Mypy] Fix typing for M models

- Link: https://github.com/vllm-project/vllm/pull/54262
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `76f3249fbdff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +513/-201, 1823 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +21/-7 (28 lines); hunks: -45,7 +45,11; -241,12 +245,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, _get_mm_fields_config, _get_prompt_updates, image_replacement, touching `get_dummy_mm_data, _get_mm_fields_config, _get_prompt_updates`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +21/-7 (28 lines); hunks: -45,7 +45,11; -241,12 +245,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, _get_mm_fields_config, _get_prompt_updates, image_replacement
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -45,7 +45,11 @@
-from vllm.config.multimodal import BaseDummyOptions
+from vllm.config.multimodal import (
+    BaseDummyOptions,
+    ImageDummyOptions,
+    VideoDummyOptions,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +21/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- Link: https://github.com/vllm-project/vllm/pull/52136
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_use/test_muse_glimmer.py`, `vllm/model_executor/models/muse_glimmer.py`; associated commits `8c1557a79c53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2002 files, +15050/-14295, 84301 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +7/-6 (13 lines); hunks: -114,7 +114,8; -485,15 +486,17 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: _text_config, video_replacement, _muse_glimmer_use_qk_norm, _muse_glimmer_use_attn_output_gate, touching `_text_config, video_replacement, _muse_glimmer_use_qk_norm`; `tests/tool_use/test_muse_glimmer.py` modified +2/-1 (3 lines); hunks: -220,7 +220,8 @@ def test_reasoning_then_parallel_calls():; symbols: test_reasoning_then_parallel_calls, _stream, touching `test_reasoning_then_parallel_calls, _stream`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +7/-6 (13 lines); hunks: -114,7 +114,8; -485,15 +486,17 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: _text_config, video_replacement, _muse_glimmer_use_qk_norm, _muse_glimmer_use_attn_output_gate
  - `tests/tool_use/test_muse_glimmer.py` modified +2/-1 (3 lines); hunks: -220,7 +220,8 @@ def test_reasoning_then_parallel_calls():; symbols: test_reasoning_then_parallel_calls, _stream
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -114,7 +114,8 @@
-    (``MuseGlimmerTextConfig``)."""
+    (``MuseGlimmerTextConfig``).
+    """
@@ -485,15 +486,17 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:
-    Treat a missing/None flag as True — only an explicit ``False`` disables it."""
+    Treat a missing/None flag as True — only an explicit ``False`` disables it.
diff -- tests/tool_use/test_muse_glimmer.py
@@ -220,7 +220,8 @@ def test_reasoning_then_parallel_calls():
-    parsers; return (reasoning, content, tool_calls)."""
+    parsers; return (reasoning, content, tool_calls).
+    """
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +7/-6
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `tests/tool_use/test_muse_glimmer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53610 - [MM] Further cleanup _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53610
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `0b9e018fb941`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 74 files, +1056/-1331, 4358 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +10/-7 (17 lines); hunks: -275,16 +275,18 @@ class MuseGlimmerMultiModalProcessor(; -371,8 +373,9 @@ def _apply_hf_processor_main(; symbols: MuseGlimmerMultiModalProcessor, _apply_hf_processor_main, _get_mm_fields_config, touching `MuseGlimmerMultiModalProcessor, _apply_hf_processor_main, _get_mm_fields_config`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +10/-7 (17 lines); hunks: -275,16 +275,18 @@ class MuseGlimmerMultiModalProcessor(; -371,8 +373,9 @@ def _apply_hf_processor_main(; symbols: MuseGlimmerMultiModalProcessor, _apply_hf_processor_main, _get_mm_fields_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -275,16 +275,18 @@ class MuseGlimmerMultiModalProcessor(
-        hf_processor_mm_kwargs: Mapping[str, object],
+        hf_kwargs: Mapping[str, object],
-        valid_mm_items = mm_items.select(
-            {k for k, c in mm_items.get_all_counts().items() if c > 0}
+        mm_data, hf_kwargs, passthrough_data = self._get_hf_mm_inputs(
+            mm_items, hf_kwargs
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +10/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57212 - [CI] Ignore ruff D209, rejoin the docstrings it split, and silence incompatible-rule warnings

- Link: https://github.com/vllm-project/vllm/pull/57212
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_use/test_muse_glimmer.py`, `vllm/model_executor/models/muse_glimmer.py`; associated commits `651a88c09ac6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 693 files, +2088/-4171, 20776 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +3/-6 (9 lines); hunks: -114,8 +114,7; -489,17 +488,15 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: _text_config, video_replacement, _muse_glimmer_use_qk_norm, _muse_glimmer_use_attn_output_gate, touching `_text_config, video_replacement, _muse_glimmer_use_qk_norm`; `tests/tool_use/test_muse_glimmer.py` modified +1/-2 (3 lines); hunks: -220,8 +220,7 @@ def test_reasoning_then_parallel_calls():; symbols: test_reasoning_then_parallel_calls, _stream, touching `test_reasoning_then_parallel_calls, _stream`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +3/-6 (9 lines); hunks: -114,8 +114,7; -489,17 +488,15 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: _text_config, video_replacement, _muse_glimmer_use_qk_norm, _muse_glimmer_use_attn_output_gate
  - `tests/tool_use/test_muse_glimmer.py` modified +1/-2 (3 lines); hunks: -220,8 +220,7 @@ def test_reasoning_then_parallel_calls():; symbols: test_reasoning_then_parallel_calls, _stream
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -114,8 +114,7 @@
-    (``MuseGlimmerTextConfig``).
-    """
+    (``MuseGlimmerTextConfig``)."""
@@ -489,17 +488,15 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:
-    Treat a missing/None flag as True — only an explicit ``False`` disables it.
-    """
diff -- tests/tool_use/test_muse_glimmer.py
@@ -220,8 +220,7 @@ def test_reasoning_then_parallel_calls():
-    parsers; return (reasoning, content, tool_calls).
-    """
+    parsers; return (reasoning, content, tool_calls)."""
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +3/-6
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +1/-2
- Risk and verification: The selected diff files include tests in `tests/tool_use/test_muse_glimmer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57576 - [Multimodal] Type dummy options per modality

- Link: https://github.com/vllm-project/vllm/pull/57576
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `8a5cf5438728`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 93 files, +461/-720, 3441 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +4/-12 (16 lines); hunks: -45,11 +45,7; -234,7 +230,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +4/-12 (16 lines); hunks: -45,11 +45,7; -234,7 +230,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -45,11 +45,7 @@
-from vllm.config.multimodal import (
-    BaseDummyOptions,
-    ImageDummyOptions,
-    VideoDummyOptions,
-)
+from vllm.config.multimodal import MultiModalDummyOptions
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +4/-12
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51043 - [MyPy][2/N] Fix mypy errors in small tests/ dirs

- Link: https://github.com/vllm-project/vllm/pull/51043
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_use/test_muse_glimmer.py`; associated commits `5dd693122c51`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 71 files, +491/-301, 2803 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_use/test_muse_glimmer.py` modified +36/-20 (56 lines); hunks: -24,9 +24,11; -61,10 +63,21 @@ class _FakeReq:; symbols: _FakeReq, _req, _fake_req, test_single_tool_call_after_reasoning, touching `_FakeReq, _req, _fake_req`.
- Code diff details:
  - `tests/tool_use/test_muse_glimmer.py` modified +36/-20 (56 lines); hunks: -24,9 +24,11; -61,10 +63,21 @@ class _FakeReq:; symbols: _FakeReq, _req, _fake_req, test_single_tool_call_after_reasoning
- Key code excerpts:

```diff
diff -- tests/tool_use/test_muse_glimmer.py
@@ -24,9 +24,11 @@
+from typing import cast
+from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
@@ -61,10 +63,21 @@ class _FakeReq:
-def _req(*names):
+def _fake_req() -> ChatCompletionRequest:
+    return cast(ChatCompletionRequest, _FakeReq())
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +36/-20
- Risk and verification: The selected diff files include tests in `tests/tool_use/test_muse_glimmer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60522 - [Misc] mv chat_utils.py to renderers.

- Link: https://github.com/vllm-project/vllm/pull/60522
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/muse_glimmer_tool_parser.py`; associated commits `c1692c85f162`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 101 files, +185/-187, 1564 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +1/-1 (2 lines); hunks: -41,7 +41,6; -56,6 +55,7.
- Code diff details:
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +1/-1 (2 lines); hunks: -41,7 +41,6; -56,6 +55,7
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/muse_glimmer_tool_parser.py
@@ -41,7 +41,6 @@
-from vllm.entrypoints.chat_utils import make_tool_call_id
@@ -56,6 +55,7 @@
+from vllm.renderers.chat_utils import make_tool_call_id
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/tool_parsers/muse_glimmer_tool_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57322 - [Frontend] Support CustomToolCall in the non-Harmony Responses API

- Link: https://github.com/vllm-project/vllm/pull/57322
- Status/date: merged / 2026-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_use/test_muse_glimmer.py`, `vllm/tool_parsers/muse_glimmer_tool_parser.py`; associated commits `83773ecdf3ce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +698/-72, 1342 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-2 (9 lines); hunks: -38,7 +38,7; -228,7 +228,12 @@ def adjust_request(; symbols: adjust_request, touching `adjust_request`; `tests/tool_use/test_muse_glimmer.py` modified +13/-0 (13 lines); hunks: -29,6 +29,7; -400,3 +401,15 @@ def test_exact_match_kept():; symbols: test_exact_match_kept, test_named_custom_tool_choice_skips_structured_outputs, touching `test_exact_match_kept, test_named_custom_tool_choice_skips_structured_outputs`.
- Code diff details:
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-2 (9 lines); hunks: -38,7 +38,7; -228,7 +228,12 @@ def adjust_request(; symbols: adjust_request
  - `tests/tool_use/test_muse_glimmer.py` modified +13/-0 (13 lines); hunks: -29,6 +29,7; -400,3 +401,15 @@ def test_exact_match_kept():; symbols: test_exact_match_kept, test_named_custom_tool_choice_skips_structured_outputs
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/muse_glimmer_tool_parser.py
@@ -38,7 +38,7 @@
-from openai.types.responses import ToolChoiceFunction
+from openai.types.responses import ToolChoiceCustom, ToolChoiceFunction
@@ -228,7 +228,12 @@ def adjust_request(
-                tool_choice, (ChatCompletionNamedToolChoiceParam, ToolChoiceFunction)
+                tool_choice,
+                (
diff -- tests/tool_use/test_muse_glimmer.py
@@ -29,6 +29,7 @@
+from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
@@ -400,3 +401,15 @@ def test_exact_match_kept():
+def test_named_custom_tool_choice_skips_structured_outputs():
+    # Custom tools ride the function shim; a named custom choice must skip
+    # the base adjust_request like a named function choice does.
+    request = ResponsesRequest(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-2
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +13/-0
- Risk and verification: The selected diff files include tests in `tests/tool_use/test_muse_glimmer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-models/Muse-Glimmer-30B.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/meta-models/Muse-Glimmer-30B.yaml` added +380/-0 (380 lines); hunks: -0,0 +1,380.
- Code diff details:
  - `recipes/models/meta-models/Muse-Glimmer-30B.yaml` added +380/-0 (380 lines); hunks: -0,0 +1,380
- Key code excerpts:

```diff
diff -- recipes/models/meta-models/Muse-Glimmer-30B.yaml
@@ -0,0 +1,380 @@
+meta:
+  title: "Muse Glimmer 30B"
+  slug: "muse-glimmer-30b"
+  provider: "Muse (Meta)"
+  description: "Dense 29.6B vision-language model with a ViT-G/14 perception encoder and 128K context, distilled from Muse Spark for local agentic use. Emits channel-scoped reason
+  date_added: 2026-08-09
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/meta-models/Muse-Glimmer-30B.yaml` added +380/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/meta-models/Muse-Glimmer-30B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62207 - [Frontend] Add Muse Spark Open reasoning and tool parsers

- Link: https://github.com/vllm-project/vllm/pull/62207
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_use/test_muse_glimmer.py`, `vllm/reasoning/muse_glimmer_reasoning_parser.py`, `vllm/tool_parsers/muse_glimmer_tool_parser.py`; associated commits `3497d72a72cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +3141/-827, 4097 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-500 (507 lines); hunks: -1,506 +1,13; symbols: _decode_value, _iter_messages, _trailing_partial_marker_len, _safe_open_body, touching `_decode_value, _iter_messages, _trailing_partial_marker_len`; `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +4/-321 (325 lines); hunks: -1,327 +1,10; symbols: _current_assistant_turn, _trim_open_body, MuseGlimmerReasoningParser, __init__, touching `_current_assistant_turn, _trim_open_body, MuseGlimmerReasoningParser`; `tests/tool_use/test_muse_glimmer.py` modified +19/-0 (19 lines); hunks: -413,3 +413,22 @@ def test_named_custom_tool_choice_skips_structured_outputs():; symbols: test_named_custom_tool_choice_skips_structured_outputs, test_recipient_less_content_keeps_glimmer_behavior, touching `test_named_custom_tool_choice_skips_structured_outputs, test_recipient_less_content_keeps_glimmer_behavior`.
- Code diff details:
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-500 (507 lines); hunks: -1,506 +1,13; symbols: _decode_value, _iter_messages, _trailing_partial_marker_len, _safe_open_body
  - `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +4/-321 (325 lines); hunks: -1,327 +1,10; symbols: _current_assistant_turn, _trim_open_body, MuseGlimmerReasoningParser, __init__
  - `tests/tool_use/test_muse_glimmer.py` modified +19/-0 (19 lines); hunks: -413,3 +413,22 @@ def test_named_custom_tool_choice_skips_structured_outputs():; symbols: test_named_custom_tool_choice_skips_structured_outputs, test_recipient_less_content_keeps_glimmer_behavior
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/muse_glimmer_tool_parser.py
@@ -1,506 +1,13 @@
-"""ATEM tool-call parser for MuseGlimmer.
-Faithful port of the MuseGlimmer ``response_schema`` tool-call contract from the
-HuggingFace MuseGlimmer export (``convert_muse_glimmer_weights_to_hf.py``:
-``MUSE_GLIMMER_RESPONSE_SCHEMA``).
+"""Compatibility entry point for the Muse Glimmer tool parser."""
-MuseGlimmer emits tool calls in an XML-ish ATEM format inside channel-scoped messages:
diff -- vllm/reasoning/muse_glimmer_reasoning_parser.py
@@ -1,327 +1,10 @@
-"""Reasoning-content parser for MuseGlimmer.
-Port of the ``reasoning_content`` rule from the HuggingFace MuseGlimmer
-``MUSE_GLIMMER_RESPONSE_SCHEMA`` (synced with internal master). MuseGlimmer emits
-chain-of-thought in ``to=self`` channels delimited by ``<|message|>`` ... ``<|eom|>``:
-    to=self<|message|>...reasoning...<|eom|>
-A turn may contain several ``to=self`` blocks interleaved with tool calls, and a
diff -- tests/tool_use/test_muse_glimmer.py
@@ -413,3 +413,22 @@ def test_named_custom_tool_choice_skips_structured_outputs():
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-500; `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +4/-321
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +19/-0
- Risk and verification: The selected diff files include tests in `tests/tool_use/test_muse_glimmer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60823 - [Chore] Port more vendored configs and processors to upstream Transformers

- Link: https://github.com/vllm-project/vllm/pull/60823
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `19997aac51d9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +514/-2688, 4293 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/transformers_utils/processors/muse_glimmer.py` removed +0/-582 (582 lines); hunks: -1,582 +0,0; symbols: _grid_size, MuseGlimmerImageProcessor, __init__, _to_norm_tensor, touching `_grid_size, MuseGlimmerImageProcessor, __init__`; `vllm/model_executor/models/muse_glimmer.py` modified +150/-425 (575 lines); hunks: -39,9 +39,8; -83,7 +82,6; symbols: _text_config, _vision_config, _muse_glimmer_has_vision, MuseGlimmerImagePixelInputs, touching `_text_config, _vision_config, _muse_glimmer_has_vision`; `vllm/transformers_utils/configs/muse_glimmer.py` removed +0/-389 (389 lines); hunks: -1,389 +0,0; symbols: _default_no_rope_layers, MuseGlimmerTextConfig, __init__, MuseGlimmerVisionConfig, touching `_default_no_rope_layers, MuseGlimmerTextConfig, __init__`.
- Code diff details:
  - `vllm/transformers_utils/processors/muse_glimmer.py` removed +0/-582 (582 lines); hunks: -1,582 +0,0; symbols: _grid_size, MuseGlimmerImageProcessor, __init__, _to_norm_tensor
  - `vllm/model_executor/models/muse_glimmer.py` modified +150/-425 (575 lines); hunks: -39,9 +39,8; -83,7 +82,6; symbols: _text_config, _vision_config, _muse_glimmer_has_vision, MuseGlimmerImagePixelInputs
  - `vllm/transformers_utils/configs/muse_glimmer.py` removed +0/-389 (389 lines); hunks: -1,389 +0,0; symbols: _default_no_rope_layers, MuseGlimmerTextConfig, __init__, MuseGlimmerVisionConfig
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/muse_glimmer.py
@@ -1,582 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-"""HuggingFace processor for the MuseGlimmer multimodal model (text + image + video).
-This packages MuseGlimmer's vision preprocessing and token-span expansion the standard
-HF way, so you can do:
-    processor = AutoProcessor.from_pretrained(hf_dir, trust_remote_code=True)
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -39,9 +39,8 @@
-from PIL import Image
-from transformers import BatchFeature
+from transformers import BatchFeature, MuseGlimmerConfig, MuseGlimmerProcessor
@@ -83,7 +82,6 @@
-from vllm.transformers_utils.processors.muse_glimmer import MuseGlimmerProcessor
@@ -114,49 +112,36 @@ def _text_config(config):
diff -- vllm/transformers_utils/configs/muse_glimmer.py
@@ -1,389 +0,0 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/transformers_utils/processors/muse_glimmer.py` removed +0/-582; `vllm/model_executor/models/muse_glimmer.py` modified +150/-425; `vllm/transformers_utils/configs/muse_glimmer.py` removed +0/-389
- Risk and verification: Runtime changes concentrate in `vllm/transformers_utils/processors/muse_glimmer.py`, `vllm/model_executor/models/muse_glimmer.py`, `vllm/transformers_utils/configs/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64920 - [Model] Muse Glimmer: reuse in-tree RMSNorm / GemmaRMSNorm

- Link: https://github.com/vllm-project/vllm/pull/64920
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `f4aeb1cb8b29`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +20/-50, 128 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +20/-50 (70 lines); hunks: -54,6 +54,7; -343,41 +344,6 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: video_replacement, MuseGlimmerRMSNorm, __init__, _norm, touching `video_replacement, MuseGlimmerRMSNorm, __init__`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +20/-50 (70 lines); hunks: -54,6 +54,7; -343,41 +344,6 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: video_replacement, MuseGlimmerRMSNorm, __init__, _norm
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -54,6 +54,7 @@
+from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
@@ -343,41 +344,6 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:
-class MuseGlimmerRMSNorm(nn.Module):
-    """RMSNorm mirroring HF MuseGlimmer exactly (fp32 compute, cast at the end).
-    ``normed = _norm(x.float()) * (w.float() + weight_offset)`` cast back to the
-    input dtype. When ``with_scale`` is False the layer is weightless (used for
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +20/-50
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61448 - [ROCm][Model] Add fusions for Muse Glimmer for AMD backend

- Link: https://github.com/vllm-project/vllm/pull/61448
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py`, `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py`, `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py`; associated commits `266e163d1e80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +700/-4, 765 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: _zero_weight, _fused_muse_qk_rope_cache_impl, _fused_muse_qk_rope_cache_fake, MuseGlimmerQkRopeCachePattern, touching `_zero_weight, _fused_muse_qk_rope_cache_impl, _fused_muse_qk_rope_cache_fake`; `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py` added +135/-0 (135 lines); hunks: -0,0 +1,135; symbols: _IdentityAttention, forward, _make_layer, _TwoMuseLayers, touching `_IdentityAttention, forward, _make_layer`; `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: MuseSandwichNormPattern, __init__, pattern, _pattern, touching `MuseSandwichNormPattern, __init__, pattern`.
- Code diff details:
  - `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: _zero_weight, _fused_muse_qk_rope_cache_impl, _fused_muse_qk_rope_cache_fake, MuseGlimmerQkRopeCachePattern
  - `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py` added +135/-0 (135 lines); hunks: -0,0 +1,135; symbols: _IdentityAttention, forward, _make_layer, _TwoMuseLayers
  - `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: MuseSandwichNormPattern, __init__, pattern, _pattern
- Key code excerpts:

```diff
diff -- vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py
@@ -0,0 +1,274 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import inspect
+from functools import cache
+from typing import TYPE_CHECKING, cast
+import torch
diff -- tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py
@@ -0,0 +1,135 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Muse's sandwich norm fusion, including the decoder-layer boundary."""
+from types import SimpleNamespace
+import pytest
+import torch
diff -- vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py
@@ -0,0 +1,101 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py` added +274/-0; `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` added +101/-0
  - tests: `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py` added +135/-0
- Risk and verification: The selected diff files include tests in `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- Link: https://github.com/vllm-project/vllm/pull/65158
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_use/test_muse_glimmer.py`, `tests/tool_use/test_muse_glimmer_parse_delta.py`, `vllm/model_executor/models/muse_glimmer.py`; associated commits `9b9bd049a736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1847 files, +15690/-15306, 84674 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +16/-16 (32 lines); hunks: -2,27 +2,27; -107,9 +107,9; symbols: _text_config, touching `_text_config`; `tests/tool_use/test_muse_glimmer.py` modified +7/-7 (14 lines); hunks: -11,15 +11,15; -73,7 +73,7 @@ def _fake_req() -> ChatCompletionRequest:; symbols: _fake_req, _req, _call, test_reasoning_then_parallel_calls, touching `_fake_req, _req, _call`; `tests/tool_use/test_muse_glimmer_parse_delta.py` modified +4/-4 (8 lines); hunks: -4,11 +4,11.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +16/-16 (32 lines); hunks: -2,27 +2,27; -107,9 +107,9; symbols: _text_config
  - `tests/tool_use/test_muse_glimmer.py` modified +7/-7 (14 lines); hunks: -11,15 +11,15; -73,7 +73,7 @@ def _fake_req() -> ChatCompletionRequest:; symbols: _fake_req, _req, _call, test_reasoning_then_parallel_calls
  - `tests/tool_use/test_muse_glimmer_parse_delta.py` modified +4/-4 (8 lines); hunks: -4,11 +4,11
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -2,27 +2,27 @@
-Native port of the MuseGlimmer text decoder (``MuseGlimmerForCausalLM``). The text
+Native port of the MuseGlimmer text decoder (`MuseGlimmerForCausalLM`). The text
-  * SiLU-gated MLP (``hidden_activation="silu"``), not Gemma's gelu-tanh.
+  * SiLU-gated MLP (`hidden_activation="silu"`), not Gemma's gelu-tanh.
-  * Per-layer sandwich RMSNorms with a baked ``+1`` weight offset
-    (``x * (1 + w)``), matching Gemma, but with distinct eps for the
diff -- tests/tool_use/test_muse_glimmer.py
@@ -11,15 +11,15 @@
-     ``<atem:invoke>`` echoed inside reasoning must never become a call);
+     `<atem:invoke>` echoed inside reasoning must never become a call);
-     ``content=None`` and starving the tool parser;
+     `content=None` and starving the tool parser;
-     truncation isolation for an unterminated ``to=self`` block;
+     truncation isolation for an unterminated `to=self` block;
diff -- tests/tool_use/test_muse_glimmer_parse_delta.py
@@ -4,11 +4,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +16/-16
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +7/-7; `tests/tool_use/test_muse_glimmer_parse_delta.py` modified +4/-4
- Risk and verification: The selected diff files include tests in `tests/tool_use/test_muse_glimmer.py`, `tests/tool_use/test_muse_glimmer_parse_delta.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `examples/tool_chat_template_muse_glimmer.jinja`, `recipes/models/meta-models/Muse-Glimmer-30B.yaml`, `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py`, `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py`, `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` and 8 files; associated commits `1bd28e713bb9`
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

### PR #66608 - [Bugfix][Multimodal] Pass only the video count to get_num_frames_with_most_features

- Link: https://github.com/vllm-project/vllm/pull/66608
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `b6f417fcd1c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +154/-131, 714 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +6/-6 (12 lines); hunks: -165,7 +165,9 @@ def get_mm_max_tokens_per_item(; -185,11 +187,9 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_mm_max_tokens_per_item, get_image_size_with_most_features, get_num_frames_with_most_features, get_dummy_mm_data, touching `get_mm_max_tokens_per_item, get_image_size_with_most_features, get_num_frames_with_most_features`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +6/-6 (12 lines); hunks: -165,7 +165,9 @@ def get_mm_max_tokens_per_item(; -185,11 +187,9 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_mm_max_tokens_per_item, get_image_size_with_most_features, get_num_frames_with_most_features, get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -165,7 +165,9 @@ def get_mm_max_tokens_per_item(
-        num_frames = self.get_num_frames_with_most_features(seq_len, mm_counts)
+        num_frames = self.get_num_frames_with_most_features(
+            seq_len, mm_counts.get("video", 0)
+        )
@@ -185,11 +187,9 @@ def get_image_size_with_most_features(self) -> ImageSize:
-    def get_num_frames_with_most_features(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +6/-6
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64822 - [Perf][Model] Muse vision encoders: no GPU CPU syncs, build Glimmer's vision prep once per call

- Link: https://github.com/vllm-project/vllm/pull/64822
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `63e75b2093c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +464/-140, 774 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +135/-114 (249 lines); hunks: -84,6 +84,7; -535,132 +536,134 @@ def __init__(self, config: MuseGlimmerConfig, prefix: st...; symbols: __init__, _make_2d_rope, _get_pos_emb, _get_pos_emb_layout, touching `__init__, _make_2d_rope, _get_pos_emb`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +135/-114 (249 lines); hunks: -84,6 +84,7; -535,132 +536,134 @@ def __init__(self, config: MuseGlimmerConfig, prefix: st...; symbols: __init__, _make_2d_rope, _get_pos_emb, _get_pos_emb_layout
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -84,6 +84,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -535,132 +536,134 @@ def __init__(self, config: MuseGlimmerConfig, prefix: str = "") -> None:
-        self, grid_height: int, grid_width: int, device: torch.device
+        self, height: torch.Tensor, width: torch.Tensor
-                torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=device)
+                torch.arange(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +135/-114
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68021 - [Bugfix] Muse Glimmer: fix vision embedding order

- Status/date: merged / 2026-11-17T14:19:17Z
- Manual diff review of all 2 changed files, +7/−4, 40 diff lines. [Upstream PR](https://github.com/vllm-project/vllm/pull/68021)

The trainer lays out its sampled vision position grid using height first with xy indexing. The serving path generated a different flattened order for the interpolated position embeddings.

MuseGlimmerVisionEncoder._get_pos_emb_layout swaps the two grid dimensions before computing bilinear sample indices and weights. The changed reference now passes pos_h, pos_w in that order to torch.meshgrid. [Source at the reviewed revision](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/model_executor/models/muse_glimmer.py#L558)

```python
grid_height, grid_width = grid_width, grid_height
```

The patch changes muse_glimmer.py and tests/models/multimodal/generation/test_muse_vision_encoders.py. Its CUDA test compares a random float64 table sampled by the layout against grid_sample with align_corners=False. Retain rectangular grid cases to expose transposed coordinates.

### PR #67972 - [Bugfix][Tool Parser][Rust Frontend] Muse: map ` . ` back to a registered bare tool

- Link: https://github.com/vllm-project/vllm/pull/67972
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tool_use/test_muse_glimmer.py`; associated commits `014649a2c8c5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +188/-25, 285 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tool_use/test_muse_glimmer.py` modified +7/-0 (7 lines); hunks: -366,6 +366,13 @@ def test_doubled_bare_name_collapses():; symbols: test_doubled_bare_name_collapses, test_bare_name_with_any_suffix_collapses, test_namespaced_name_preserved, touching `test_doubled_bare_name_collapses, test_bare_name_with_any_suffix_collapses, test_namespaced_name_preserved`; `vllm/tool_parsers/muse_tool_parser.py` modified +16/-4 (20 lines); hunks: -334,9 +334,13 @@ def _normalize_name(emitted: str, registered: set[str]) ->...; -346,7 +350,15 @@ def _normalize_name(emitted: str, registered: set[str]) ->...; symbols: _normalize_name, touching `_normalize_name`.
- Code diff details:
  - `tests/tool_use/test_muse_glimmer.py` modified +7/-0 (7 lines); hunks: -366,6 +366,13 @@ def test_doubled_bare_name_collapses():; symbols: test_doubled_bare_name_collapses, test_bare_name_with_any_suffix_collapses, test_namespaced_name_preserved
  - `vllm/tool_parsers/muse_tool_parser.py` modified +16/-4 (20 lines); hunks: -334,9 +334,13 @@ def _normalize_name(emitted: str, registered: set[str]) ->...; -346,7 +350,15 @@ def _normalize_name(emitted: str, registered: set[str]) ->...; symbols: _normalize_name
- Key code excerpts:

```diff
diff -- tests/tool_use/test_muse_glimmer.py
@@ -366,6 +366,13 @@ def test_doubled_bare_name_collapses():
+def test_bare_name_with_any_suffix_collapses():
+    out = MuseGlimmerToolParser.extract_tool_calls(
+        T, _call("Bash.command"), _req("Bash")
+    )
+    assert out.tool_calls[0].function.name == "Bash"
diff -- vllm/tool_parsers/muse_tool_parser.py
@@ -334,9 +334,13 @@ def _normalize_name(emitted: str, registered: set[str]) -> str:
-        the model duly emits `get_weather.get_weather`. Collapsing that
-        doubled form is safe: head and tail are identical and the collapsed
-        name is registered.
+        the model fills in the `*`: with the name again
+        (`get_weather.get_weather`), but also with a parameter, a verb or
+        nothing (`get_weather.city`, `get_weather.fetch`, `get_weather.`).
```

- Extracted files (not manually reviewed):
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +7/-0
  - runtime: `vllm/tool_parsers/muse_tool_parser.py` modified +16/-4
- Risk and verification: The selected diff files include tests in `tests/tool_use/test_muse_glimmer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70858 - [CI] Add pre-commit dead code check using unref

- Link: https://github.com/vllm-project/vllm/pull/70858
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/muse_glimmer.py`; associated commits `0e7d89931640`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 194 files, +1870/-581, 4925 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/muse_glimmer.py` modified +0/-3 (3 lines); hunks: -51,7 +51,6; -104,8 +103,6; symbols: _text_config, touching `_text_config`.
- Code diff details:
  - `vllm/model_executor/models/muse_glimmer.py` modified +0/-3 (3 lines); hunks: -51,7 +51,6; -104,8 +103,6; symbols: _text_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -51,7 +51,6 @@
-from vllm.logger import init_logger
@@ -104,8 +103,6 @@
-logger = init_logger(__name__)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #73017 - [CI] Run the API server tests on both frontends from `tests/entrypoints/e2e`

- Link: https://github.com/vllm-project/vllm/pull/73017
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py`, `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py`; associated commits `d7530769bbcf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 435 files, +5228/-4497, 11981 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py` renamed +0/-0 (0 lines); `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py` renamed +0/-0 (0 lines); `.buildkite/test_areas/entrypoints.yaml` modified +176/-90 (266 lines); hunks: -33,13 +33,15 @@ steps:; -52,6 +54,46 @@ steps:; `.buildkite/intel_jobs/entrypoints_intel.yaml` modified +84/-58 (142 lines); hunks: -18,16 +18,15 @@ steps:; -43,16 +42,16 @@ steps:.
- Code diff details:
  - `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py` renamed +0/-0 (0 lines)
  - `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py` renamed +0/-0 (0 lines)
  - `.buildkite/test_areas/entrypoints.yaml` modified +176/-90 (266 lines); hunks: -33,13 +33,15 @@ steps:; -52,6 +54,46 @@ steps:
  - `.buildkite/intel_jobs/entrypoints_intel.yaml` modified +84/-58 (142 lines); hunks: -18,16 +18,15 @@ steps:; -43,16 +42,16 @@ steps:
  - `.buildkite/test_areas/model_executor.yaml` modified +6/-6 (12 lines); hunks: -17,7 +17,7 @@ steps:; -29,7 +29,7 @@ steps:
- Key code excerpts:

```diff
diff -- .buildkite/test_areas/entrypoints.yaml
@@ -33,13 +33,15 @@ steps:
-  - tests/entrypoints/unit_tests
-  - tests/entrypoints/launchers
-  - tests/entrypoints/common
+  - tests/entrypoints/unit_tests/misc
+  - tests/entrypoints/unit_tests/cli
+  - tests/entrypoints/unit_tests/launchers
diff -- .buildkite/intel_jobs/entrypoints_intel.yaml
@@ -18,16 +18,15 @@ steps:
-  - tests/entrypoints/unit_tests
-  - tests/entrypoints/launchers
-  - tests/entrypoints/common
-  - tests/entrypoints/rl/weight_transfer
+  - tests/entrypoints/unit_tests/misc
+  - tests/entrypoints/unit_tests/common
diff -- .buildkite/test_areas/model_executor.yaml
@@ -17,7 +17,7 @@ steps:
```

- Extracted files (not manually reviewed):
  - tests: `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py` renamed +0/-0; `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py` renamed +0/-0
  - runtime: `.buildkite/test_areas/entrypoints.yaml` modified +176/-90; `.buildkite/intel_jobs/entrypoints_intel.yaml` modified +84/-58; `.buildkite/test_areas/model_executor.yaml` modified +6/-6
- Risk and verification: The selected diff files include tests in `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py`, `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67111 - [Bugfix][Multimodal] Size multimodal profiling from the processor's effective kwargs

- Link: https://github.com/vllm-project/vllm/pull/67111
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_muse_glimmer.py`; associated commits `e70e2c1516f1`
- Generated inventory (not a manual audit): GitHub files API, 17 files, +2206/-177, 2912 patch lines available.

- `tests/models/multimodal/processing/test_muse_glimmer.py` added +480/-0 (480 lines); hunks: -0,0 +1,480; symbols: _video, _budget_and_dummy, test_profiling_reads_scoped_processor_kwargs, test_dummy_fills_budget_for_non_square_token_limits
- `vllm/model_executor/models/qwen2_vl.py` modified +282/-33 (315 lines); hunks: -26,7 +26,7; -87,6 +87,7; symbols: get_mm_max_tokens_per_item, get_extra_profiled_modalities, _get_vision_info, closest_factor_pair
- `vllm/model_executor/models/muse_glimmer.py` modified +193/-46 (239 lines); hunks: -31,10 +31,12; -44,7 +46,11; symbols: _muse_glimmer_has_vision, _has_size_hint, _get_canvas_with_most_tokens, _video_timestamp_text
- `vllm/model_executor/models/embedding_gemma2.py` modified +120/-45 (165 lines); hunks: -6,6 +6,7; -21,8 +22,10; symbols: get_default_tok_params, behavior, get_mm_max_tokens_per_item, get_max_video_frames
- `vllm/multimodal/encoder_budget.py` modified +49/-6 (55 lines); hunks: -204,15 +204,15 @@ def get_dummy_encoder_profile_inputs(; -223,12 +223,55 @@ def get_dummy_encoder_profile_inputs(; symbols: get_dummy_encoder_profile_inputs, _get_dummy_encoder_profile_remainder, get_dummy_encoder_profile_single_input
- `vllm/multimodal/processing/context.py` modified +38/-0 (38 lines); hunks: -618,6 +618,44 @@ def _merge_and_resolve_mm_processor_kwargs(; symbols: _merge_and_resolve_mm_processor_kwargs, get_mm_processor_defaults, mm_processor_defaults, _get_effective_mm_processor_kwargs
- `vllm/model_executor/models/bailing_moe_v3_vl.py` modified +7/-28 (35 lines); hunks: -13,8 +13,6; -30,7 +28,7; symbols: get_mm_max_tokens_per_item, _get_video_size_with_most_features, _get_video_default_size, BailingMoeV3VLDummyInputsBuilder
- `vllm/model_executor/models/qwen2_5_omni_thinker.py` modified +28/-4 (32 lines); hunks: -22,7 +22,7; -492,6 +492,14 @@ def get_target_channels(self) -> int:; symbols: get_target_channels, get_supported_mm_limits, get_extra_profiled_modalities, _get_videos_kwargs

```diff
diff -- tests/models/multimodal/processing/test_muse_glimmer.py
@@ -0,0 +1,480 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import numpy as np
+import pytest
+from PIL import Image
+from vllm.config import SchedulerConfig, VllmConfig
diff -- vllm/model_executor/models/qwen2_vl.py
@@ -26,7 +26,7 @@
-from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
+from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
@@ -87,6 +87,7 @@
+from vllm.multimodal.video_prune.evs import compute_retained_tokens_count
@@ -983,6 +984,26 @@ def get_mm_max_tokens_per_item(
+    def get_extra_profiled_modalities(
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -31,10 +31,12 @@
```

### PR #75897 - [Recipe] Add meta-models/Muse-Glimmer-1.5-30B

- Link: https://github.com/vllm-project/vllm/pull/75897
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`; associated commits `4ad0b8659f1b`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +197/-0, 198 patch lines available.

- `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` added +197/-0 (197 lines); hunks: -0,0 +1,197

```diff
diff -- recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml
@@ -0,0 +1,197 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "Muse Glimmer 1.5 30B"
+  slug: "muse-glimmer-1.5-30b"
+  provider: "Muse (Meta)"
+  description: "Dense 29.6B vision-language model (including a ~1.8B ViT-G/14 perception encoder) with a 1M-token context, built on Muse Glimmer 1.0 for agentic and coding work on
```

### PR #75925 - [Recipe] Add RTX 5090 / RTX Pro 6000 and default DGX Spark to NVFP4 for Muse-Glimmer-1.5-30B

- Link: https://github.com/vllm-project/vllm/pull/75925
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`; associated commits `3cb6484ce443`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +31/-11, 120 patch lines available.

- `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` modified +31/-11 (42 lines); hunks: -6,17 +6,22 @@ meta:; -41,6 +46,9 @@ model:

```diff
diff -- recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml
@@ -6,17 +6,22 @@ meta:
-  date_updated: 2026-12-19
+  date_updated: 2026-12-20
+  default_variant:
+    dgx_spark_gb10: nvfp4
+    rtx_pro_6000: nvfp4
+    rtx_pro_6000: supported
```

### PR #75957 - [Recipe] Add RTX 4090 to NVFP4 for Muse-Glimmer-1.5-30B

- Link: https://github.com/vllm-project/vllm/pull/75957
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`; associated commits `210f14df5791`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +59/-4, 126 patch lines available.

- `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` modified +59/-4 (63 lines); hunks: -23,6 +23,8 @@ meta:; -73,6 +75,10 @@ features:

```diff
diff -- recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml
@@ -23,6 +23,8 @@ meta:
+    # Restricted profile: the NVFP4 checkpoint, weight-only, with the limits below.
+    rtx_4090: verified
@@ -73,6 +75,10 @@ features:
+          # RTX 4090 keeps the 16 requests of its hardware_overrides (omit --max-num-seqs 64) and pins
+          # the KV cache at 3 GB: with the drafter, --max-model-len auto fits only ~62K tokens.
+          rtx_4090:
```

### PR #75696 - [Model] Add Muse Glimmer 1.5 support

- Link: https://github.com/vllm-project/vllm/pull/75696
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/muse_glimmer_tool_parser.py`; associated commits `db427dc2d09f`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +721/-78, 1255 patch lines available.

- `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +2/-2 (4 lines); hunks: -9,5 +9,5; symbols: MuseGlimmerToolParser

```diff
diff -- vllm/tool_parsers/muse_glimmer_tool_parser.py
@@ -9,5 +9,5 @@
-    _content_recipients = (None, "user")
-    _non_tool_recipients = ("self", "user")
+    _content_recipients = (None, "user", "commentary")
+    _non_tool_recipients = ("self", "user", "commentary")
```

### PR #76086 - [Perf][Model] Optimize the Muse Glimmer 1.5 decoder and enable NVFP4 on MI355X

- Link: https://github.com/vllm-project/vllm/pull/76086
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py`, `tests/models/muse_glimmer/test_amd_nvfp4.py`, `tests/models/muse_glimmer/test_decoder.py`, `tests/models/muse_glimmer/test_decoder_kernels.py`, `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py` and 12 files; associated commits `f84f11ae3ded`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +1487/-102, 1916 patch lines available.

- `vllm/models/muse_glimmer/amd/nvfp4.py` added +413/-0 (413 lines); hunks: -0,0 +1,413; symbols: _dot_pair, _gemv, _decode_pair, _decode
- `vllm/models/muse_glimmer/common/model.py` renamed +222/-72 (294 lines); hunks: -47,7 +47,6; -62,6 +61,7; symbols: _text_config, __init__, forward, _can_pack_output_gate
- `vllm/models/muse_glimmer/common/kernels.py` added +270/-0 (270 lines); hunks: -0,0 +1,270; symbols: _apply_gate_kernel, apply_packed_gate, _weightless_qk_norm_rope_kernel, fused_weightless_qk_norm_rope
- `tests/models/muse_glimmer/test_amd_nvfp4.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: test_glimmer_modelopt_dispatch_stays_local, test_glimmer_assistant_requires_matching_recipe, _dense_nvfp4_reference, test_glimmer_nvfp4_linear
- `tests/models/muse_glimmer/test_decoder.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: test_glimmer_qkv_gate_mapping_keeps_mlp_and_vision_shards, _engine_config, test_glimmer_graphs_without_compile, test_glimmer_output_gate_requires_matching_precision
- `tests/models/muse_glimmer/test_decoder_kernels.py` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: test_weightless_qk_norm_rope, test_glimmer_packed_gate, test_scale_and_soft_cap_all_bf16_logits, test_scale_and_soft_cap_preserves_fp32_head
- `vllm/models/muse_glimmer/__init__.py` added +7/-0 (7 lines); hunks: -0,0 +1,7
- `vllm/models/muse_glimmer/amd/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2

```diff
diff -- vllm/models/muse_glimmer/amd/nvfp4.py
@@ -0,0 +1,413 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Muse Glimmer's mixed NVFP4 checkpoint and W4A16 assistant on CDNA4."""
+from copy import copy
+import torch
+import torch.nn.functional as F
diff -- vllm/models/muse_glimmer/common/model.py
@@ -47,7 +47,6 @@
-from vllm.compilation.decorators import support_torch_compile
@@ -62,6 +61,7 @@
+from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
@@ -71,13 +71,39 @@
-from vllm.model_executor.layers.rotary_embedding import get_rope
+from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding, get_rope
diff -- vllm/models/muse_glimmer/common/kernels.py
@@ -0,0 +1,270 @@
```

### PR #76016 - [Bugfix][EPD] Declare embedding fields for Muse Glimmer

- Link: https://github.com/vllm-project/vllm/pull/76016
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_muse_glimmer.py`, `vllm/models/muse_glimmer/common/model.py`; associated commits `d6448767469f`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +144/-10, 223 patch lines available.

- `vllm/models/muse_glimmer/common/model.py` modified +75/-10 (85 lines); hunks: -58,7 +58,7; -86,6 +86,7; symbols: MuseGlimmerVideoPixelInputs, _video_metadata_fields, MuseGlimmerMultiModalDataParser, _parse_video_data
- `tests/models/multimodal/processing/test_muse_glimmer.py` modified +69/-0 (69 lines); hunks: -3,17 +3,43; -28,6 +54,49 @@ def _video(num_frames: int, height: int, width: int) -> tuple...; symbols: test_rejects_supplied_embeddings, _video, test_metadata_only_roundtrip, _budget_and_dummy

```diff
diff -- vllm/models/muse_glimmer/common/model.py
@@ -58,7 +58,7 @@
-from vllm.inputs import MultiModalDataDict
+from vllm.inputs import ModalityData, MultiModalDataDict
@@ -86,6 +86,7 @@
+from vllm.model_executor.models.qwen2_vl import Qwen2VLMultiModalDataParser
@@ -105,8 +106,18 @@
-from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
diff -- tests/models/multimodal/processing/test_muse_glimmer.py
@@ -3,17 +3,43 @@
+import torch
+from vllm.distributed.ec_transfer.ec_connector.utils import (
+    PlaceholderMetadataResolver,
+    collect_ec_item_metadata,
+)
+from vllm.models.muse_glimmer.common.model import MuseGlimmerMultiModalDataParser
```

### PR #77283 - [Recipe][ROCm] Muse Glimmer 1.5: use AITER attention on AMD

- Link: https://github.com/vllm-project/vllm/pull/77283
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`; associated commits `d7ba924e334e`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +7/-1, 29 patch lines available.

- `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` modified +7/-1 (8 lines); hunks: -6,7 +6,7 @@ meta:; -22,6 +22,7 @@ meta:

```diff
diff -- recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml
@@ -6,7 +6,7 @@ meta:
-  date_updated: 2026-12-20
+  date_updated: 2026-12-23
@@ -22,6 +22,7 @@ meta:
+    mi355x: verified
@@ -135,6 +136,11 @@ compatible_strategies:
+  amd:
```

### PR #76657 - [MM] Support mm_device_do_normalize for Muse Glimmer

- Link: https://github.com/vllm-project/vllm/pull/76657
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py`, `vllm/models/muse_glimmer/common/model.py`; associated commits `f508d14d7151`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +70/-1, 128 patch lines available.

- `tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_ppl
- `vllm/models/muse_glimmer/common/model.py` modified +18/-1 (19 lines); hunks: -62,6 +62,10; -1027,6 +1031,7 @@ def __init__(; symbols: __init__, _pool_video_features, _normalize_pixel_values, _forward_chunk

```diff
diff -- tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py
@@ -0,0 +1,51 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from tests.models.utils import GenerateModelInfo
+from tests.utils import large_gpu_mark
+from .ppl_utils import vqa_ppl_test
diff -- vllm/models/muse_glimmer/common/model.py
@@ -62,6 +62,10 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import (
+    IdentityInputNorm,
+    build_mm_input_norm,
+)
@@ -1027,6 +1031,7 @@ def __init__(
+        input_norm: nn.Module | None = None,
```

### PR #77528 - [Bugfix][CI] Pin Muse-Glimmer PPL reference per platform

- Link: https://github.com/vllm-project/vllm/pull/77528
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py`; associated commits `c15c67d0d653`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +7/-1, 42 patch lines available.

- `tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py` modified +5/-0 (5 lines); hunks: -11,6 +11,10; -47,5 +51,6 @@ def test_ppl(; symbols: test_ppl
- `.buildkite/test_areas/models_multimodal.yaml` modified +0/-1 (1 lines); hunks: -304,7 +304,6 @@ steps:

```diff
diff -- tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py
@@ -11,6 +11,10 @@
+# Left to itself the template puts today's date in the prompt, which moves the
+# scores; pin it to the day hf_ppl was measured on.
+CHAT_TEMPLATE_KWARGS = {"current_date": "2026-12-22"}
@@ -47,5 +51,6 @@ def test_ppl(
+        chat_template_kwargs=CHAT_TEMPLATE_KWARGS,
diff -- .buildkite/test_areas/models_multimodal.yaml
@@ -304,7 +304,6 @@ steps:
-      timeout_in_minutes: 90
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
