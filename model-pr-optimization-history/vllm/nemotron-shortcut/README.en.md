# vLLM Nemotron Shortcut Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tests/models/nemotron_shortcut/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/configuration_nemotron4.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/moe/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/moe/test_kernels.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71541](https://github.com/vllm-project/vllm/pull/71541), [#71555](https://github.com/vllm-project/vllm/pull/71555) |
| `tests/models/nemotron_shortcut/moe/test_moe.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71540](https://github.com/vllm-project/vllm/pull/71540) |
| `tests/models/nemotron_shortcut/moe/test_overlap.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/moe/test_selection.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71285](https://github.com/vllm-project/vllm/pull/71285) |
| `tests/models/nemotron_shortcut/sdsa/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` | [#71062](https://github.com/vllm-project/vllm/pull/71062) |
| `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69738](https://github.com/vllm-project/vllm/pull/69738), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72213](https://github.com/vllm-project/vllm/pull/72213), [#72514](https://github.com/vllm-project/vllm/pull/72514) |
| `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#72213](https://github.com/vllm-project/vllm/pull/72213) |
| `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` | [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72514](https://github.com/vllm-project/vllm/pull/72514) |
| `tests/models/nemotron_shortcut/test_gdp_kernels.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71316](https://github.com/vllm-project/vllm/pull/71316) |
| `tests/models/nemotron_shortcut/test_gdp_sharding.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/test_mtp.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/test_pp_engine.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71285](https://github.com/vllm-project/vllm/pull/71285) |
| `tests/models/nemotron_shortcut/test_sdsa_engine.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69642](https://github.com/vllm-project/vllm/pull/69642), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#71546](https://github.com/vllm-project/vllm/pull/71546), [#72213](https://github.com/vllm-project/vllm/pull/72213) |
| `tests/models/nemotron_shortcut/test_video_processing.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#69642](https://github.com/vllm-project/vllm/pull/69642), [#69772](https://github.com/vllm-project/vllm/pull/69772) |
| `tests/models/nemotron_shortcut/test_vision.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `tests/models/nemotron_shortcut/utils.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/gdp.py` | [#52962](https://github.com/vllm-project/vllm/pull/52962), [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71316](https://github.com/vllm-project/vllm/pull/71316) |
| `vllm/models/nemotron_shortcut/nvidia/mlp.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/model.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69642](https://github.com/vllm-project/vllm/pull/69642), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71333](https://github.com/vllm-project/vllm/pull/71333), [#71546](https://github.com/vllm-project/vllm/pull/71546), [#72213](https://github.com/vllm-project/vllm/pull/72213) |
| `vllm/models/nemotron_shortcut/nvidia/moe/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/moe/config.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71555](https://github.com/vllm-project/vllm/pull/71555) |
| `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71555](https://github.com/vllm-project/vllm/pull/71555), [#72653](https://github.com/vllm-project/vllm/pull/72653) |
| `vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71541](https://github.com/vllm-project/vllm/pull/71541), [#71555](https://github.com/vllm-project/vllm/pull/71555) |
| `vllm/models/nemotron_shortcut/nvidia/moe/kernels.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/moe/layer.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71540](https://github.com/vllm-project/vllm/pull/71540) |
| `vllm/models/nemotron_shortcut/nvidia/moe/runner.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/mtp.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#72213](https://github.com/vllm-project/vllm/pull/72213) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/__init__.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71062](https://github.com/vllm-project/vllm/pull/71062) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72213](https://github.com/vllm-project/vllm/pull/72213), [#72514](https://github.com/vllm-project/vllm/pull/72514) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69738](https://github.com/vllm-project/vllm/pull/69738), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72514](https://github.com/vllm-project/vllm/pull/72514) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` | [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69738](https://github.com/vllm-project/vllm/pull/69738) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/mask.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69738](https://github.com/vllm-project/vllm/pull/69738), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71276](https://github.com/vllm-project/vllm/pull/71276), [#72213](https://github.com/vllm-project/vllm/pull/72213), [#72514](https://github.com/vllm-project/vllm/pull/72514) |
| `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` | [#71062](https://github.com/vllm-project/vllm/pull/71062) |
| `vllm/models/nemotron_shortcut/nvidia/vision.py` | [#68198](https://github.com/vllm-project/vllm/pull/68198), [#69642](https://github.com/vllm-project/vllm/pull/69642), [#69772](https://github.com/vllm-project/vllm/pull/69772), [#71062](https://github.com/vllm-project/vllm/pull/71062), [#71333](https://github.com/vllm-project/vllm/pull/71333), [#71846](https://github.com/vllm-project/vllm/pull/71846) |

## PR Coverage Summary

- Git timeline checked through [5f121cffb499](https://github.com/vllm-project/vllm/commit/5f121cffb49909094ea8bc34ed6523656296afb0) on 2026-12-12
- Git-traced PRs: 19
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 19
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-11-22 | [#68198](https://github.com/vllm-project/vllm/pull/68198) | merged | [Model] Add Nemotron Shortcut (text, MTP, vision-language) | `vllm/models/nemotron_shortcut/nvidia/vision.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`, `vllm/models/nemotron_shortcut/nvidia/model.py` |
| 2026-11-25 | [#69738](https://github.com/vllm-project/vllm/pull/69738) | merged | [Perf][Model] Nemotron Shortcut SDSA: convert NVFP4 K/V once per request by key position | `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` |
| 2026-11-25 | [#69642](https://github.com/vllm-project/vllm/pull/69642) | merged | [Bugfix][Nemotron Shortcut] Fix refits and match training video preprocessing | `tests/models/nemotron_shortcut/test_video_processing.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` |
| 2026-11-30 | [#62891](https://github.com/vllm-project/vllm/pull/62891) | merged | [MyPy][9/N] Parent rollups and enable `tests/` | `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/test_video_processing.py`, `tests/models/nemotron_shortcut/moe/test_selection.py` |
| 2026-12-02 | [#71285](https://github.com/vllm-project/vllm/pull/71285) | merged | [Bugfix][MoE] Support Nemotron Shortcut BF16 without an explicit backend flag | `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/moe/test_selection.py`, `vllm/model_executor/models/config.py` |
| 2026-12-03 | [#71333](https://github.com/vllm-project/vllm/pull/71333) | merged | [Model] Nemotron Shortcut: support batch-sharded sampling | `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py` |
| 2026-12-03 | [#71276](https://github.com/vllm-project/vllm/pull/71276) | merged | [Feature][Nemotron Shortcut] Long-context BF16 serving: bounded SDSA workspaces and SDSA decode context parallelism | `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` |
| 2026-12-04 | [#71316](https://github.com/vllm-project/vllm/pull/71316) | merged | [Bugfix][Model] Nemotron Shortcut: remove GPU syncs from ragged MTP verify in GDP | `tests/models/nemotron_shortcut/test_gdp_kernels.py`, `vllm/models/nemotron_shortcut/nvidia/gdp.py` |
| 2026-12-07 | [#71555](https://github.com/vllm-project/vllm/pull/71555) | merged | [Feature][Model] Add ordered Nemotron Shortcut expert sums | `tests/models/nemotron_shortcut/moe/test_kernels.py`, `vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py`, `vllm/models/nemotron_shortcut/nvidia/moe/config.py` |
| 2026-12-07 | [#71546](https://github.com/vllm-project/vllm/pull/71546) | merged | [Bugfix][Model] Allow bucketed Nemotron Shortcut sparse refits | `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `vllm/models/nemotron_shortcut/nvidia/model.py` |
| 2026-12-07 | [#71540](https://github.com/vllm-project/vllm/pull/71540) | merged | [Bugfix][Model] Track Nemotron Shortcut expert refits | `tests/models/nemotron_shortcut/moe/test_moe.py`, `vllm/models/nemotron_shortcut/nvidia/moe/layer.py` |
| 2026-12-07 | [#71541](https://github.com/vllm-project/vllm/pull/71541) | merged | [Bugfix][Model] Preserve Nemotron Shortcut MXFP8 scale addresses | `tests/models/nemotron_shortcut/moe/test_kernels.py`, `vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py` |
| 2026-12-07 | [#72213](https://github.com/vllm-project/vllm/pull/72213) | merged | [Spec Decode][Nemotron Shortcut] Reuse SDSA indices across MTP drafts | `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` |
| 2026-12-08 | [#71846](https://github.com/vllm-project/vllm/pull/71846) | merged | [Misc] Raise the minimum Transformers version to 5.18.0 | `vllm/models/nemotron_shortcut/nvidia/vision.py`, `vllm/model_executor/models/llava_onevision.py`, `tests/models/multimodal/processing/test_llava_onevision.py` |
| 2026-12-08 | [#72514](https://github.com/vllm-project/vllm/pull/72514) | merged | [Bugfix][Model] SDSA: fix the MTP head's union prefill masks | `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` |
| 2026-12-08 | [#69772](https://github.com/vllm-project/vllm/pull/69772) | merged | [Model] Nemotron Shortcut: EVS video token pruning for frames and tubelets | `vllm/models/nemotron_shortcut/nvidia/vision.py`, `tests/models/nemotron_shortcut/test_video_processing.py` |
| 2026-12-08 | [#72653](https://github.com/vllm-project/vllm/pull/72653) | merged | [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups) | `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` |
| 2026-12-09 | [#71062](https://github.com/vllm-project/vllm/pull/71062) | merged | [Perf][Model] Nemotron Shortcut SDSA: block-outer KV cache | `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` |
| 2026-12-10 | [#52962](https://github.com/vllm-project/vllm/pull/52962) | merged | [Mamba] Add INT8/FP8 Mamba2 SSM cache dtypes for FlashInfer ReplaySSM | `vllm/models/nemotron_shortcut/nvidia/gdp.py` |

## Per-PR Diff Audit Cards

### PR #68198 - [Model] Add Nemotron Shortcut (text, MTP, vision-language)

- Link: https://github.com/vllm-project/vllm/pull/68198
- Status/date: merged / 2026-11-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/__init__.py`, `tests/models/nemotron_shortcut/configuration_nemotron4.py`, `tests/models/nemotron_shortcut/moe/__init__.py`, `tests/models/nemotron_shortcut/moe/test_kernels.py`, `tests/models/nemotron_shortcut/moe/test_moe.py` and 38 files; associated commits `0fa666893b29`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +9593/-0, 9694 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/vision.py` added +1140/-0 (1140 lines); hunks: -0,0 +1,1140; symbols: get_video_temporal_patch_size, select_video_frame_count, pad_to_temporal_multiple, group_frames_into_tubelets, touching `get_video_temporal_patch_size, select_video_frame_count, pad_to_temporal_multiple`; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` added +929/-0 (929 lines); hunks: -0,0 +1,929; symbols: SdsaConfig, decode, prefill, fused, touching `SdsaConfig, decode, prefill`; `vllm/models/nemotron_shortcut/nvidia/model.py` added +833/-0 (833 lines); hunks: -0,0 +1,833; symbols: NemotronShortcutAttention, __init__, forward, project, touching `NemotronShortcutAttention, __init__, forward`; `vllm/models/nemotron_shortcut/nvidia/gdp.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: gdp_state_dtype, gdp_state_shape, missing_gdp_kernels, gdp_prefill, touching `gdp_state_dtype, gdp_state_shape, missing_gdp_kernels`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` added +1140/-0 (1140 lines); hunks: -0,0 +1,1140; symbols: get_video_temporal_patch_size, select_video_frame_count, pad_to_temporal_multiple, group_frames_into_tubelets
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` added +929/-0 (929 lines); hunks: -0,0 +1,929; symbols: SdsaConfig, decode, prefill, fused
  - `vllm/models/nemotron_shortcut/nvidia/model.py` added +833/-0 (833 lines); hunks: -0,0 +1,833; symbols: NemotronShortcutAttention, __init__, forward, project
  - `vllm/models/nemotron_shortcut/nvidia/gdp.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: gdp_state_dtype, gdp_state_shape, missing_gdp_kernels, gdp_prefill
  - `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` added +704/-0 (704 lines); hunks: -0,0 +1,704; symbols: DispatchedTokens, dispatch_tokens, run_experts, combine_tokens
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -0,0 +1,1140 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
+"""Nemotron Shortcut vision-language model.
+The vision tower is vLLM's Pixtral encoder and the projector is Mistral3's
+spatial merger, in front of the Nemotron Shortcut language model.
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py
@@ -0,0 +1,929 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SDSA selection: each query row's exact Top-K keys, by one of two selectors.
+Dense: score every key of the row's request, then Top-K.
+Fused: sample a threshold, select candidates in one sweep, exact Top-K among
+them. SAMPLES keys of every PAGES 64-key pages are scored, each at its own
diff -- vllm/models/nemotron_shortcut/nvidia/model.py
@@ -0,0 +1,833 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/vision.py` added +1140/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` added +929/-0; `vllm/models/nemotron_shortcut/nvidia/model.py` added +833/-0; `vllm/models/nemotron_shortcut/nvidia/gdp.py` added +766/-0; `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` added +704/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` added +666/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/nemotron_shortcut/nvidia/vision.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`, `vllm/models/nemotron_shortcut/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69738 - [Perf][Model] Nemotron Shortcut SDSA: convert NVFP4 K/V once per request by key position

- Link: https://github.com/vllm-project/vllm/pull/69738
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`; associated commits `99d66fffac23`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +473/-70, 746 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +351/-55 (406 lines); hunks: -4,13 +4,17; -24,7 +28,11; symbols: supported_kv_cache_layouts, _nvfp4_prefill_launches, SdsaAttentionImpl, __init__, touching `supported_kv_cache_layouts, _nvfp4_prefill_launches, SdsaAttentionImpl`; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +83/-0 (83 lines); hunks: -24,6 +24,7; -453,3 +454,85 @@ def test_union_warm_up(monkeypatch, workspace_init) -> None:; symbols: test_union_warm_up, test_nvfp4_prefill_launches, test_nvfp4_writer_and_conversion_roundtrip, touching `test_union_warm_up, test_nvfp4_prefill_launches, test_nvfp4_writer_and_conversion_roundtrip`; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +28/-11 (39 lines); hunks: -88,7 +88,7 @@ class SdsaConfig:; -301,21 +301,27 @@ def _token_slots_kernel(; symbols: SdsaConfig, decode, _token_slots_kernel, _token_slots, touching `SdsaConfig, decode, _token_slots_kernel`; `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` modified +11/-4 (15 lines); hunks: -55,10 +55,17 @@ def missing_requirements() -> tuple[str, ...]:; symbols: missing_requirements, has_nvfp4_kv_gather, has_nvfp4_kv_conversion, check_requirements, touching `missing_requirements, has_nvfp4_kv_gather, has_nvfp4_kv_conversion`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +351/-55 (406 lines); hunks: -4,13 +4,17; -24,7 +28,11; symbols: supported_kv_cache_layouts, _nvfp4_prefill_launches, SdsaAttentionImpl, __init__
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +83/-0 (83 lines); hunks: -24,6 +24,7; -453,3 +454,85 @@ def test_union_warm_up(monkeypatch, workspace_init) -> None:; symbols: test_union_warm_up, test_nvfp4_prefill_launches, test_nvfp4_writer_and_conversion_roundtrip
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +28/-11 (39 lines); hunks: -88,7 +88,7 @@ class SdsaConfig:; -301,21 +301,27 @@ def _token_slots_kernel(; symbols: SdsaConfig, decode, _token_slots_kernel, _token_slots
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` modified +11/-4 (15 lines); hunks: -55,10 +55,17 @@ def missing_requirements() -> tuple[str, ...]:; symbols: missing_requirements, has_nvfp4_kv_gather, has_nvfp4_kv_conversion, check_requirements
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py
@@ -4,13 +4,17 @@
+import numpy as np
-from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import has_nvfp4_kv_gather
+from vllm.logger import init_logger
+from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import (
+    has_nvfp4_kv_conversion,
+)
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py
@@ -24,6 +24,7 @@
+from vllm.utils.torch_utils import nvfp4_split_data_scale
@@ -453,3 +454,85 @@ def test_union_warm_up(monkeypatch, workspace_init) -> None:
+def test_nvfp4_prefill_launches() -> None:
+    """A prefill whose rows select at least its context converts it densely;
+    one whose regions exceed the workspace splits into launches that fit."""
+    launches, groups = backend._nvfp4_prefill_launches(
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py
@@ -88,7 +88,7 @@ class SdsaConfig:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +351/-55; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +28/-11; `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` modified +11/-4
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +83/-0
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69642 - [Bugfix][Nemotron Shortcut] Fix refits and match training video preprocessing

- Link: https://github.com/vllm-project/vllm/pull/69642
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `tests/models/nemotron_shortcut/test_video_processing.py`, `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `aec644a8f9e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +424/-95, 684 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/test_video_processing.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: processor, process, test_t1_timestamps_survive_cache, test_loader_labels_and_frame_cap, touching `processor, process, test_t1_timestamps_survive_cache`; `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +130/-95 (225 lines); hunks: -11,9 +11,11; -69,6 +71,9; symbols: resize_video_frame, get_video_temporal_patch_size, training_video_frame_times, NemotronShortcutVideoBackend, touching `resize_video_frame, get_video_temporal_patch_size, training_video_frame_times`; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +15/-0 (15 lines); hunks: -28,6 +28,19; -48,6 +61,8 @@ def run(path, index_topk, **kwargs) -> tuple[list, dict]:; symbols: refit_weight_buckets, run, touching `refit_weight_buckets, run`; `vllm/models/nemotron_shortcut/nvidia/model.py` modified +5/-0 (5 lines); hunks: -576,6 +576,8 @@ def mix(self, *projections: torch.Tensor) -> torch.Tensor:; -586,6 +588,9 @@ def check_sdsa_indexer_loaded(model: nn.Module, loaded: set[...; symbols: mix, check_sdsa_indexer_loaded, skip_indexer_weights, touching `mix, check_sdsa_indexer_loaded, skip_indexer_weights`.
- Code diff details:
  - `tests/models/nemotron_shortcut/test_video_processing.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: processor, process, test_t1_timestamps_survive_cache, test_loader_labels_and_frame_cap
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +130/-95 (225 lines); hunks: -11,9 +11,11; -69,6 +71,9; symbols: resize_video_frame, get_video_temporal_patch_size, training_video_frame_times, NemotronShortcutVideoBackend
  - `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +15/-0 (15 lines); hunks: -28,6 +28,19; -48,6 +61,8 @@ def run(path, index_topk, **kwargs) -> tuple[list, dict]:; symbols: refit_weight_buckets, run
  - `vllm/models/nemotron_shortcut/nvidia/model.py` modified +5/-0 (5 lines); hunks: -576,6 +576,8 @@ def mix(self, *projections: torch.Tensor) -> torch.Tensor:; -586,6 +588,9 @@ def check_sdsa_indexer_loaded(model: nn.Module, loaded: set[...; symbols: mix, check_sdsa_indexer_loaded, skip_indexer_weights
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/test_video_processing.py
@@ -0,0 +1,274 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import numpy as np
+import pytest
+import torch
+from PIL import Image
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -11,9 +11,11 @@
-from functools import cached_property
+from functools import cached_property, partial
+import cv2
+import numpy as np
@@ -69,6 +71,9 @@
+from vllm.transformers_utils.processors.nano_nemotron_vl import (
diff -- tests/models/nemotron_shortcut/test_sdsa_engine.py
@@ -28,6 +28,19 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/test_video_processing.py` added +274/-0; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +15/-0
  - runtime: `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +130/-95; `vllm/models/nemotron_shortcut/nvidia/model.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/test_video_processing.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62891 - [MyPy][9/N] Parent rollups and enable `tests/`

- Link: https://github.com/vllm-project/vllm/pull/62891
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` and 6 files; associated commits `deeb0ad9511b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 93 files, +433/-348, 2703 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +12/-5 (17 lines); hunks: -125,7 +125,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; -136,7 +136,9 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; symbols: __init__, check, test_decode_cudagraph_replays_changed_metadata, touching `__init__, check, test_decode_cudagraph_replays_changed_metadata`; `tests/models/nemotron_shortcut/test_video_processing.py` modified +3/-1 (4 lines); hunks: -1,6 +1,8; -209,7 +211,7 @@ def test_video_resize_is_independent_of_checkpoint_image_size(; symbols: test_video_resize_is_independent_of_checkpoint_image_size, touching `test_video_resize_is_independent_of_checkpoint_image_size`; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +2/-1 (3 lines); hunks: -100,7 +100,7 @@ def test_mixed_precision_resolves_each_expert_group(monkeypa...; -127,6 +127,7 @@ def test_unquantized_experts_prefer_flashinfer(monkeypatch,...; symbols: test_mixed_precision_resolves_each_expert_group, test_unquantized_experts_prefer_flashinfer, touching `test_mixed_precision_resolves_each_expert_group, test_unquantized_experts_prefer_flashinfer`; `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-1 (2 lines); hunks: -32,7 +32,7 @@ def run(path, pipeline_parallel_size: int) -> list:; symbols: run, touching `run`.
- Code diff details:
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +12/-5 (17 lines); hunks: -125,7 +125,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; -136,7 +136,9 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; symbols: __init__, check, test_decode_cudagraph_replays_changed_metadata
  - `tests/models/nemotron_shortcut/test_video_processing.py` modified +3/-1 (4 lines); hunks: -1,6 +1,8; -209,7 +211,7 @@ def test_video_resize_is_independent_of_checkpoint_image_size(; symbols: test_video_resize_is_independent_of_checkpoint_image_size
  - `tests/models/nemotron_shortcut/moe/test_selection.py` modified +2/-1 (3 lines); hunks: -100,7 +100,7 @@ def test_mixed_precision_resolves_each_expert_group(monkeypa...; -127,6 +127,7 @@ def test_unquantized_experts_prefer_flashinfer(monkeypatch,...; symbols: test_mixed_precision_resolves_each_expert_group, test_unquantized_experts_prefer_flashinfer
  - `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-1 (2 lines); hunks: -32,7 +32,7 @@ def run(path, pipeline_parallel_size: int) -> list:; symbols: run
  - `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +1/-1 (2 lines); hunks: -53,7 +53,7 @@ def run(path, index_topk, **kwargs) -> tuple[list, dict]:; symbols: run
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py
@@ -125,7 +125,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0) -> None:
-            if core.impl.fp8_kv:
+            if core.impl.fp8_kv:  # type: ignore[attr-defined]
@@ -136,7 +136,9 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0) -> None:
-            spec = cache.get_kv_cache_config(config).spec
+            kv_cache_config = cache.get_kv_cache_config(config)
+            assert kv_cache_config is not None
diff -- tests/models/nemotron_shortcut/test_video_processing.py
@@ -1,6 +1,8 @@
+from typing import cast
@@ -209,7 +211,7 @@ def test_video_resize_is_independent_of_checkpoint_image_size(
-    [video] = builder.get_dummy_mm_data(4096, {"video": 1}, {})["video"]
+    [video] = cast(list, builder.get_dummy_mm_data(4096, {"video": 1}, {})["video"])
diff -- tests/models/nemotron_shortcut/moe/test_selection.py
@@ -100,7 +100,7 @@ def test_mixed_precision_resolves_each_expert_group(monkeypatch):
-        (0, "NemotronShortcutModelOptNvFp4MoEMethod", (quant.nvfp4_config, config)),
+        (0, "NemotronShortcutModelOptNvFp4MoEMethod", (quant.nvfp4_config, config)),  # type: ignore[attr-defined]
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +12/-5; `tests/models/nemotron_shortcut/test_video_processing.py` modified +3/-1; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +2/-1; `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-1; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +1/-1; `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/test_video_processing.py`, `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71285 - [Bugfix][MoE] Support Nemotron Shortcut BF16 without an explicit backend flag

- Link: https://github.com/vllm-project/vllm/pull/71285
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`; associated commits `169477f50093`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +108/-3, 155 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/test_pp_engine.py` modified +51/-2 (53 lines); hunks: -1,7 +1,6; -73,3 +72,53 @@ def test_pp_matches_one_stage(tmp_path, monkeypatch) -> None:; symbols: test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend, touching `test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend`; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +38/-1 (39 lines); hunks: -1,6 +1,6; -13,6 +13,7; symbols: that, test_model_communication_restriction, _moe_config, touching `that, test_model_communication_restriction, _moe_config`; `vllm/model_executor/models/config.py` modified +19/-0 (19 lines); hunks: -1366,6 +1366,24 @@ def verify_and_update_model_config(cls, model_config: "Mo...; -1916,6 +1934,7 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_model_config, NemotronShortcutConfig, verify_and_update_config, NemotronHForCausalLMConfig, touching `verify_and_update_model_config, NemotronShortcutConfig, verify_and_update_config`.
- Code diff details:
  - `tests/models/nemotron_shortcut/test_pp_engine.py` modified +51/-2 (53 lines); hunks: -1,7 +1,6; -73,3 +72,53 @@ def test_pp_matches_one_stage(tmp_path, monkeypatch) -> None:; symbols: test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend
  - `tests/models/nemotron_shortcut/moe/test_selection.py` modified +38/-1 (39 lines); hunks: -1,6 +1,6; -13,6 +13,7; symbols: that, test_model_communication_restriction, _moe_config
  - `vllm/model_executor/models/config.py` modified +19/-0 (19 lines); hunks: -1366,6 +1366,24 @@ def verify_and_update_model_config(cls, model_config: "Mo...; -1916,6 +1934,7 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_model_config, NemotronShortcutConfig, verify_and_update_config, NemotronHForCausalLMConfig
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/test_pp_engine.py
@@ -1,7 +1,6 @@
-"""Pipeline parallelism through the whole engine on a tiny random-weight
-Nemotron Shortcut with `residual_in_fp32`, whose stages exchange fp32 streams."""
+"""Pipeline and expert parallelism through the engine on tiny Nemotron models."""
@@ -73,3 +72,53 @@ def test_pp_matches_one_stage(tmp_path, monkeypatch) -> None:
+def test_auto_ep_matches_explicit_backend(tmp_path, monkeypatch) -> None:
+    """Automatic EP selection must use AG/RS and preserve generated tokens."""
diff -- tests/models/nemotron_shortcut/moe/test_selection.py
@@ -1,6 +1,6 @@
-"""How Nemotron Shortcut picks its experts implementation (no GPU needed).
+"""How Nemotron Shortcut picks its experts and communication backends.
@@ -13,6 +13,7 @@
+from vllm.config import ModelConfig, ParallelConfig, VllmConfig
@@ -23,6 +24,42 @@
+from ..utils import make_config, save_checkpoint_config
diff -- vllm/model_executor/models/config.py
@@ -1366,6 +1366,24 @@ def verify_and_update_model_config(cls, model_config: "ModelConfig") -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/test_pp_engine.py` modified +51/-2; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +38/-1
  - runtime: `vllm/model_executor/models/config.py` modified +19/-0
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/moe/test_selection.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71333 - [Model] Nemotron Shortcut: support batch-sharded sampling

- Link: https://github.com/vllm-project/vllm/pull/71333
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `739290e9bef2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +6/-0, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/model.py` modified +3/-0 (3 lines); hunks: -799,6 +799,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, get_mamba_state_dtype_from_config, touching `forward, compute_logits, compute_logits_local`; `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-0 (3 lines); hunks: -1149,6 +1149,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, load_weights, touching `forward, compute_logits, compute_logits_local`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/model.py` modified +3/-0 (3 lines); hunks: -799,6 +799,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, get_mamba_state_dtype_from_config
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-0 (3 lines); hunks: -1149,6 +1149,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, load_weights
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/model.py
@@ -799,6 +799,9 @@ def forward(
+    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
+        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -1149,6 +1149,9 @@ def forward(
+    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
+        return self.language_model.compute_logits_local(hidden_states)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/model.py` modified +3/-0; `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71276 - [Feature][Nemotron Shortcut] Long-context BF16 serving: bounded SDSA workspaces and SDSA decode context parallelism

- Link: https://github.com/vllm-project/vllm/pull/71276
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` and 7 files; associated commits `800c5749fe49`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +2171/-93, 2657 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` added +728/-0 (728 lines); hunks: -0,0 +1,728; symbols: dcp_local_lengths, _order_keys, _threshold_bin, _tie_share, touching `dcp_local_lengths, _order_keys, _threshold_bin`; `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` added +548/-0 (548 lines); hunks: -0,0 +1,548; symbols: tp_group, Ranks, __init__, _wait, touching `tp_group, Ranks, __init__`; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +435/-26 (461 lines); hunks: -10,8 +10,20; -55,6 +67,9; symbols: SdsaIndexerBackend, build, DcpRound, SdsaIndexerMetadata, touching `SdsaIndexerBackend, build, DcpRound`; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +205/-24 (229 lines); hunks: -15,18 +15,29; -35,6 +46,7; symbols: SdsaIndexerCache, get_attn_backend, __init__, select, touching `SdsaIndexerCache, get_attn_backend, __init__`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` added +728/-0 (728 lines); hunks: -0,0 +1,728; symbols: dcp_local_lengths, _order_keys, _threshold_bin, _tie_share
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` added +548/-0 (548 lines); hunks: -0,0 +1,548; symbols: tp_group, Ranks, __init__, _wait
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +435/-26 (461 lines); hunks: -10,8 +10,20; -55,6 +67,9; symbols: SdsaIndexerBackend, build, DcpRound, SdsaIndexerMetadata
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +205/-24 (229 lines); hunks: -15,18 +15,29; -35,6 +46,7; symbols: SdsaIndexerCache, get_attn_backend, __init__, select
  - `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +142/-18 (160 lines); hunks: -26,6 +26,40; -44,6 +78,7 @@ def refit_weight_buckets(model: torch.nn.Module) -> None:; symbols: save_tiny_checkpoint, refit_weight_buckets, run
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py
@@ -0,0 +1,728 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SDSA under decode context parallelism (DCP), for BF16 K/V.
+With `--decode-context-parallel-size W` and W equal to the TP size, the DCP
+ranks are the TP ranks and each rank's SDSA caches (core K/V and indexer keys)
+hold the keys at positions `rank, rank + W, ...` (interleave 1): local key `j`
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py
@@ -0,0 +1,548 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SDSA under decode context parallelism (sdsa/dcp.py) on one GPU: W ranks run
+as threads, in lockstep, with emulated collectives (each rank deposits its
+input and reads every rank's; the combine merges as vLLM's DCP combine does).
+Rank r's caches hold the positions p with p % W == r, at local position
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py
@@ -10,8 +10,20 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` added +728/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +435/-26; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +205/-24; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +52/-23
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` added +548/-0; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +142/-18; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +61/-2
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71316 - [Bugfix][Model] Nemotron Shortcut: remove GPU syncs from ragged MTP verify in GDP

- Status/date: merged / 2026-12-04T04:43:06Z
- Manual diff review of all 2 changed files, +77/−5, 129 diff lines. [Upstream PR](https://github.com/vllm-project/vllm/pull/71316)

A budget-trimmed MTP verification batch can give different draft counts to different requests. Building a rectangular GDP state-slot map from those ragged rows caused device-to-host synchronization and could fail during graph capture.

NemotronShortcutGDPMixer._spec_branch passes the scheduler’s num_spec_decode_tokens to both repeat_interleave calls as output_size. It marks live indices with index_fill_ so the scalar value is passed directly to the kernel. Padding slots retain -1, preventing writes to their saved states. [Source at the reviewed revision](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/models/nemotron_shortcut/nvidia/gdp.py#L629)

```python
padded.index_fill_(0, dst, False)
```

The patch changes gdp.py and tests/models/nemotron_shortcut/test_gdp_kernels.py. For draft counts (3, 1, 0, 3) and (0, 0), the test enables sync-debug errors in eager mode and checks graph replay against eager output, convolution state and SSM state with zero tolerance.

### PR #71555 - [Feature][Model] Add ordered Nemotron Shortcut expert sums

- Status/date: merged / 2026-12-07T09:09:12Z
- Reviewed the complete four-file diff, +81/−25 in 240 diff lines. [vLLM PR #71555](https://github.com/vllm-project/vllm/pull/71555)

Nemotron Shortcut's GDN attention limits global batch invariance. Operators can request a repeatable top-k expert sum independently with `--additional-config '{"nemotron_mxfp8_ordered_finalize":true}'`. In `nvidia/moe/config.py` the option accepts a boolean and defaults to false. In `moe/experts.py`, enabling it requires the FlashInfer CuTe DSL backend. In `moe/flashinfer.py`, the backend checks that FlashInfer accepts both options below. The global batch-invariant setting can also select this expert path. [Pinned implementation](https://github.com/vllm-project/vllm/blob/4064369ebcca527d8a38bffc38090d50cd81561b/vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py#L365-L377)

```python
options.update(use_fused_finalize=False, swap_ab=True)
```

`tests/models/nemotron_shortcut/moe/test_kernels.py` exercises the default, explicitly ordered and batch-invariant modes against the quantized reference. For ordered modes it checks exact expert outputs across repeats, reversed rows and a single row. This checks the reduction locally. The PR author's TP4+EP benchmark on four GB300s measured 2.3%, 5.4% and 9.7% lower output throughput at concurrency 1, 8 and 32 with ordering enabled.

### PR #71546 - [Bugfix][Model] Allow bucketed Nemotron Shortcut sparse refits

- Status/date: merged / 2026-12-07T10:18:45Z
- Reviewed the complete two-file diff, +28/−13 in 84 diff lines. [vLLM PR #71546](https://github.com/vllm-project/vllm/pull/71546)

After dummy startup, a partial weight bucket containing a layer norm could reach the SDSA indexer completeness check before the bucket containing the indexer. In `vllm/models/nemotron_shortcut/nvidia/model.py`, `load_nemotron_shortcut_weights` still checks sparse checkpoints on their initial plain load. `check_sdsa_indexer_loaded` now allows partial buckets during a reload session and remembers a successful plain indexer validation for later buckets. [Pinned loader](https://github.com/vllm-project/vllm/blob/4064369ebcca527d8a38bffc38090d50cd81561b/vllm/models/nemotron_shortcut/nvidia/model.py#L578-L593)

```python
if weight_update_active() or getattr(model, "_sdsa_indexer_validated", False):
    return
```

`tests/models/nemotron_shortcut/test_sdsa_engine.py` exercises both sequences on each worker. Between `start_reload` and `finish_reload` send norm, indexer, then an empty bucket. Outside the session send indexer, norm, then an empty bucket. Check exact parameter values and the returned names. The upstream GB300 TP2+MTP run used a backport on an older native runtime.

### PR #71540 - [Bugfix][Model] Track Nemotron Shortcut expert refits

- Status/date: merged / 2026-12-07T11:23:17Z

Packed up/down expert projections arrive as one checkpoint tensor per projection. The MoE loader splits that tensor by expert. During a layerwise refit, vLLM attaches a temporary loader to each parameter to record which shards have arrived. Calling the routed-experts module's loader directly skipped that bookkeeping. The change dispatches each expert slice through the destination parameter. [MoE caller](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/models/nemotron_shortcut/nvidia/moe/layer.py#L213-L249) · [Reload hook](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/model_executor/model_loader/reload/layerwise.py#L151-L164).

```python
for expert_id, expert_weight in enumerate(weight):
    param.weight_loader(
```

The test loads the same packed checkpoint into a cold module and a module after reload initialization. It finalizes the reload, then compares every named parameter with zero tolerance. On GB300 the authors reported a mismatch in all 1,024 elements of the failing tensor before the fix and both cases passing afterwards. This checks weight contents. The scale-address test below exercises graph replay separately. [Full diff, 51 lines in two files, +16/−2](https://github.com/vllm-project/vllm/pull/71540/files) · [Upstream run](https://github.com/vllm-project/vllm/pull/71540).

### PR #71541 - [Bugfix][Model] Preserve Nemotron Shortcut MXFP8 scale addresses

- Status/date: merged / 2026-12-07T11:23:28Z

A CUDA Graph captures the addresses of the MMA-layout MXFP8 scales. Replacing those tensors after a refit left replay reading their old contents even when the row-major checkpoint scales had been loaded correctly. The FlashInfer expert kernel converts both scale tensors, refills the existing storage when shape, dtype and device match, and allocates its constant per-expert alpha once. A change of geometry can require new storage. [Post-load caller](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py#L245-L269) · [Storage reuse predicate](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/model_executor/utils.py#L297-L312).

```python
refill_derived(self, "_w1_sf", w1_sf)
refill_derived(self, "_w2_sf", w2_sf)
```

The kernel test captures reads of both original scales. It writes two different pairs of checkpoint values, processes the weights and replays after each update, checking the captured values and alpha identity. The authors report that all four GB300 cases failed the stale-read assertion on the baseline and passed on the patch. [Full diff, 71 lines in two files, +26/−6](https://github.com/vllm-project/vllm/pull/71541/files) · [Upstream run and build](https://github.com/vllm-project/vllm/pull/71541).

### PR #72213 - [Spec Decode][Nemotron Shortcut] Reuse SDSA indices across MTP drafts

- Status/date: merged / 2026-12-07T16:02:06Z

Repeated MTP steps previously ran the SDSA indexer projections and selection for each draft. With `index_share_for_mtp_iteration`, the first step stores logical key positions before the prefill union or page conversion. Subsequent steps reuse the last query's selection until the next target verification. Attention still projects and writes its own K/V. DCP greater than one is rejected at startup for this option.

```python
slot = tl.argmin(keys, 0, tie_break_left=True)
tl.store(indices + slot, position)
```

With draft-key inclusion enabled, a missing causal key fills a −1 slot or replaces the smallest logical position. An existing key stays in place. Review the projection bypass in model.py, the MTP configuration, logical top-k storage in prefill.py and the update in attention.py. Backend tests exercise fused/unfused prefill and unequal query lengths. The engine test compares sharing off, frozen selection and fresh draft keys. Upstream reports acceptance by SPEED Bench split at DL7, k=2048, temperature 1 and concurrency 32. Its CPU config test and predecessor GPU results have distinct revisions. [Full diff, 752 lines across seven files, +463/−18](https://github.com/vllm-project/vllm/pull/72213/files) · [Selection and KV update](https://github.com/vllm-project/vllm/blob/ea1e6f65f2fec8acafa150f4bea697fbee75bb61/vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py#L83-L191) · [Reported measurements](https://github.com/vllm-project/vllm/pull/72213).

### PR #71846 - [Misc] Raise the minimum Transformers version to 5.18.0

- Status/date: merged / 2026-12-08T01:03:45Z

Raising the Transformers floor to 5.18 also updates model configuration conventions, including the indexed-attention layer type. Check parsing of sparse-layer and MTP configuration on actual installed Transformers and checkpoint files before attributing a startup change to the kernel. This dependency change affects several model families.

`SPARSE_ATTENTION = "indexed_attention"` · [Changed source: `vllm/models/hy_v4_flash/configs.py`](https://github.com/vllm-project/vllm/blob/bc6b89ad68217d7efa9e9a59631aebc1a04464a5/vllm/models/hy_v4_flash/configs.py) · [Full patch, 647 lines, 28 files, +38/−148](https://github.com/vllm-project/vllm/pull/71846/files)

### PR #72514 - [Bugfix][Model] SDSA: fix the MTP head's union prefill masks

- Link: https://github.com/vllm-project/vllm/pull/72514
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`; associated commits `4b4f92cb994d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +51/-23, 238 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +30/-5 (35 lines); hunks: -97,7 +97,9 @@ class SdsaFixture:; -110,7 +112,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0,...; symbols: SdsaFixture, __init__, selected_positions, touching `SdsaFixture, __init__, selected_positions`; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +12/-4 (16 lines); hunks: -201,6 +201,15 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; -238,9 +247,6 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; symbols: __init__, build, _build_dcp, touching `__init__, build, _build_dcp`; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +4/-10 (14 lines); hunks: -224,13 +224,12 @@ def _split_at_indexer(vllm_config) -> None:; -243,15 +242,13 @@ def allocate_sdsa_buffers(vllm_config: VllmConfig, top_k:...; symbols: _split_at_indexer, SdsaBuffers, allocate_sdsa_buffers, __init__, touching `_split_at_indexer, SdsaBuffers, allocate_sdsa_buffers`; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +3/-2 (5 lines); hunks: -742,12 +742,14 @@ def __init__(; -861,7 +863,6 @@ def run(; symbols: __init__, run, touching `__init__, run`.
- Code diff details:
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +30/-5 (35 lines); hunks: -97,7 +97,9 @@ class SdsaFixture:; -110,7 +112,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0,...; symbols: SdsaFixture, __init__, selected_positions
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +12/-4 (16 lines); hunks: -201,6 +201,15 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; -238,9 +247,6 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; symbols: __init__, build, _build_dcp
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +4/-10 (14 lines); hunks: -224,13 +224,12 @@ def _split_at_indexer(vllm_config) -> None:; -243,15 +242,13 @@ def allocate_sdsa_buffers(vllm_config: VllmConfig, top_k:...; symbols: _split_at_indexer, SdsaBuffers, allocate_sdsa_buffers, __init__
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +3/-2 (5 lines); hunks: -742,12 +742,14 @@ def __init__(; -861,7 +863,6 @@ def run(; symbols: __init__, run
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` modified +2/-2 (4 lines); hunks: -424,8 +424,8 @@ def select_all(fixtures: list[DcpRankFixture]) -> None:; symbols: select_all
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py
@@ -97,7 +97,9 @@ class SdsaFixture:
-    def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0, lock=True) -> None:
+    def __init__(
+        self, config, sdsa_config=NVFP4_KEYS, slack=0, lock=True, prefix="test.sdsa"
+    ) -> None:
@@ -110,7 +112,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0, lock=True) -> None:
-                prefix="test.sdsa",
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py
@@ -201,6 +201,15 @@ def __init__(self, *args, block_table_width: int, **kwargs) -> None:
+        # The union core's mask rows, in one buffer that each step's plan holds:
+        # every layer on the plan, an MTP head's too, writes its rows there.
+        group = union_group(self.heads)
+        max_model_len = config.model_config.max_model_len
+        columns = union_columns(group, self.sdsa_config.top_k, max_model_len)
+        max_tokens = config.scheduler_config.max_num_batched_tokens
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py
@@ -224,13 +224,12 @@ def _split_at_indexer(vllm_config) -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +30/-5; `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` modified +2/-2
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +12/-4; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +4/-10; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69772 - [Model] Nemotron Shortcut: EVS video token pruning for frames and tubelets

- Link: https://github.com/vllm-project/vllm/pull/69772
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/test_video_processing.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`; associated commits `ef3d77311ce0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +442/-48, 682 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +274/-41 (315 lines); hunks: -8,9 +8,12; -31,6 +34,7; symbols: video_prompt_token_ids, profile_video_num_frames, _TimedVideoProcessorItems, get_max_video_frames, touching `video_prompt_token_ids, profile_video_num_frames, _TimedVideoProcessorItems`; `tests/models/nemotron_shortcut/test_video_processing.py` modified +144/-1 (145 lines); hunks: -1,6 +1,8; -18,6 +20,8; symbols: processor, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget, test_video_accepts_channels_first_tensors, touching `processor, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget, test_video_accepts_channels_first_tensors`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +274/-41 (315 lines); hunks: -8,9 +8,12; -31,6 +34,7; symbols: video_prompt_token_ids, profile_video_num_frames, _TimedVideoProcessorItems, get_max_video_frames
  - `tests/models/nemotron_shortcut/test_video_processing.py` modified +144/-1 (145 lines); hunks: -1,6 +1,8; -18,6 +20,8; symbols: processor, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget, test_video_accepts_channels_first_tensors
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/vision.py
@@ -8,9 +8,12 @@
+import contextlib
+import itertools
-from collections.abc import Iterable, Mapping, Sequence
-from functools import cached_property, partial
+from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
+from fractions import Fraction
diff -- tests/models/nemotron_shortcut/test_video_processing.py
@@ -1,6 +1,8 @@
+import bisect
+from types import SimpleNamespace
@@ -18,6 +20,8 @@
+    NemotronShortcutForConditionalGeneration,
+    video_prompt_token_ids,
@@ -33,6 +37,7 @@ def processor(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +274/-41
  - tests: `tests/models/nemotron_shortcut/test_video_processing.py` modified +144/-1
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/test_video_processing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72653 - [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups)

- Link: https://github.com/vllm-project/vllm/pull/72653
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/nemotron_shortcut/nvidia/moe/experts.py`; associated commits `0b7e4fefc40b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +142/-850, 2098 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +1/-3 (4 lines); hunks: -701,9 +701,7 @@ def _get_quant_method(; symbols: _get_quant_method, touching `_get_quant_method`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +1/-3 (4 lines); hunks: -701,9 +701,7 @@ def _get_quant_method(; symbols: _get_quant_method
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/moe/experts.py
@@ -701,9 +701,7 @@ def _get_quant_method(
-            return NemotronShortcutModelOptNvFp4MoEMethod(
-                cast(ModelOptNvFp4Config, quant_config), moe_config
-            )
+            return NemotronShortcutModelOptNvFp4MoEMethod(quant_config, moe_config)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +1/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/nemotron_shortcut/nvidia/moe/experts.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71062 - [Perf][Model] Nemotron Shortcut SDSA: block-outer KV cache

- Link: https://github.com/vllm-project/vllm/pull/71062
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` and 13 files; associated commits `b54e0cc4423e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +734/-217, 1602 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: vllm_config, default_layout, test_refuses_pp, core_spec, touching `vllm_config, default_layout, test_refuses_pp`; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +146/-37 (183 lines); hunks: -38,6 +38,11; -55,6 +60,9; symbols: SdsaIndexerBackend, get_supported_kernel_block_sizes, supports_device_cpu_query_lens_mismatch, supported_kv_cache_layouts, touching `SdsaIndexerBackend, get_supported_kernel_block_sizes, supports_device_cpu_query_lens_mismatch`; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +147/-32 (179 lines); hunks: -4,9 +4,10; -28,6 +29,8; symbols: worker_config, __init__, split_inputs, write_cached_keys, touching `worker_config, __init__, split_inputs`; `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` added +134/-0 (134 lines); hunks: -0,0 +1,134; symbols: SelfAddressed, uses_slot_mapping, from_spec, SdsaCoreSpec, touching `SelfAddressed, uses_slot_mapping, from_spec`.
- Code diff details:
  - `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: vllm_config, default_layout, test_refuses_pp, core_spec
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +146/-37 (183 lines); hunks: -38,6 +38,11; -55,6 +60,9; symbols: SdsaIndexerBackend, get_supported_kernel_block_sizes, supports_device_cpu_query_lens_mismatch, supported_kv_cache_layouts
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +147/-32 (179 lines); hunks: -4,9 +4,10; -28,6 +29,8; symbols: worker_config, __init__, split_inputs, write_cached_keys
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` added +134/-0 (134 lines); hunks: -0,0 +1,134; symbols: SelfAddressed, uses_slot_mapping, from_spec, SdsaCoreSpec
  - `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-55 (56 lines); hunks: -1,16 +1,14; -22,58 +20,6; symbols: run, test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend
- Key code excerpts:

```diff
diff -- tests/models/nemotron_shortcut/sdsa/test_block_outer.py
@@ -0,0 +1,212 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The block-outer (BLHNC) KV cache of Nemotron Shortcut, on CPU: the
+deployment the model refuses, and its block size and KV cache groups."""
+import math
+from types import SimpleNamespace
diff -- vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py
@@ -38,6 +38,11 @@
+from vllm.models.nemotron_shortcut.nvidia.sdsa.sdsa_cache import (
+    SdsaCoreSpec,
+    SdsaIndexerSpec,
+    sdsa_core_cache_dtypes,
+)
@@ -55,6 +60,9 @@
diff -- tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py
@@ -4,9 +4,10 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` added +212/-0; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +147/-32; `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-55
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +146/-37; `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` added +134/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +24/-11; `vllm/models/nemotron_shortcut/nvidia/model.py` modified +25/-3; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +18/-10
- Risk and verification: The selected diff files include tests in `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52962 - [Mamba] Add INT8/FP8 Mamba2 SSM cache dtypes for FlashInfer ReplaySSM

- Link: https://github.com/vllm-project/vllm/pull/52962
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/nemotron_shortcut/nvidia/gdp.py`; associated commits `07973b48b581`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +948/-98, 1767 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +2/-2 (4 lines); hunks: -16,7 +16,7; -45,7 +45,7; symbols: gdp_state_dtype, touching `gdp_state_dtype`.
- Code diff details:
  - `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +2/-2 (4 lines); hunks: -16,7 +16,7; -45,7 +45,7; symbols: gdp_state_dtype
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/gdp.py
@@ -16,7 +16,7 @@
-from vllm.config.cache import MambaDType
+from vllm.config.cache import MambaDType, MambaSSMDType
@@ -45,7 +45,7 @@
-    mamba_ssm_cache_dtype: MambaDType = "auto",
+    mamba_ssm_cache_dtype: MambaSSMDType = "auto",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/nemotron_shortcut/nvidia/gdp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
