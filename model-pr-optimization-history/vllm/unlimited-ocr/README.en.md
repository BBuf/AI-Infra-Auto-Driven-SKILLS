# vLLM Unlimited-OCR / Unlimited-OCR v2 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/baidu/Unlimited-OCR.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302) |
| `tests/models/multimodal/generation/test_unlimited_ocr.py` | [#63373](https://github.com/vllm-project/vllm/pull/63373), [#64016](https://github.com/vllm-project/vllm/pull/64016), [#66031](https://github.com/vllm-project/vllm/pull/66031), [#66046](https://github.com/vllm-project/vllm/pull/66046), [#66495](https://github.com/vllm-project/vllm/pull/66495), [#66982](https://github.com/vllm-project/vllm/pull/66982), [#66994](https://github.com/vllm-project/vllm/pull/66994), [#68254](https://github.com/vllm-project/vllm/pull/68254) |
| `tests/models/multimodal/processing/test_unlimited_ocr.py` | [#61946](https://github.com/vllm-project/vllm/pull/61946), [#63120](https://github.com/vllm-project/vllm/pull/63120), [#63373](https://github.com/vllm-project/vllm/pull/63373), [#64016](https://github.com/vllm-project/vllm/pull/64016), [#64342](https://github.com/vllm-project/vllm/pull/64342), [#66031](https://github.com/vllm-project/vllm/pull/66031), [#66473](https://github.com/vllm-project/vllm/pull/66473), [#66638](https://github.com/vllm-project/vllm/pull/66638), [#68254](https://github.com/vllm-project/vllm/pull/68254), [#68623](https://github.com/vllm-project/vllm/pull/68623) |
| `tests/v1/attention/test_unlimited_ocr2.py` | [#61452](https://github.com/vllm-project/vllm/pull/61452), [#64016](https://github.com/vllm-project/vllm/pull/64016), [#66031](https://github.com/vllm-project/vllm/pull/66031), [#66046](https://github.com/vllm-project/vllm/pull/66046), [#66982](https://github.com/vllm-project/vllm/pull/66982) |
| `tests/v1/logits_processors/test_unlimited_ocr2_page_guard.py` | [#64016](https://github.com/vllm-project/vllm/pull/64016) |
| `vllm/model_executor/models/unlimited_ocr.py` | [#46564](https://github.com/vllm-project/vllm/pull/46564), [#47102](https://github.com/vllm-project/vllm/pull/47102), [#53275](https://github.com/vllm-project/vllm/pull/53275), [#53610](https://github.com/vllm-project/vllm/pull/53610), [#58239](https://github.com/vllm-project/vllm/pull/58239), [#61946](https://github.com/vllm-project/vllm/pull/61946), [#63120](https://github.com/vllm-project/vllm/pull/63120), [#63373](https://github.com/vllm-project/vllm/pull/63373), [#64016](https://github.com/vllm-project/vllm/pull/64016), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66638](https://github.com/vllm-project/vllm/pull/66638), [#66859](https://github.com/vllm-project/vllm/pull/66859), ... (15 total) |
| `vllm/model_executor/models/unlimited_ocr2.py` | [#64016](https://github.com/vllm-project/vllm/pull/64016), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/renderers/unlimited_ocr2.py` | [#64016](https://github.com/vllm-project/vllm/pull/64016) |
| `vllm/transformers_utils/configs/unlimited_ocr.py` | [#46564](https://github.com/vllm-project/vllm/pull/46564), [#64016](https://github.com/vllm-project/vllm/pull/64016) |
| `vllm/transformers_utils/processors/unlimited_ocr.py` | [#46564](https://github.com/vllm-project/vllm/pull/46564), [#64016](https://github.com/vllm-project/vllm/pull/64016), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#71612](https://github.com/vllm-project/vllm/pull/71612) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 26
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 27
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-06-28 | [#46564](https://github.com/vllm-project/vllm/pull/46564) | merged | [Model] Support Unlimited OCR | `vllm/model_executor/models/unlimited_ocr.py`, `vllm/transformers_utils/processors/unlimited_ocr.py`, `vllm/transformers_utils/configs/unlimited_ocr.py` |
| 2026-07-03 | [#47102](https://github.com/vllm-project/vllm/pull/47102) | merged | Add Triton Backend for Unlimited-OCR R-SWA | `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-08-22 | [#53275](https://github.com/vllm-project/vllm/pull/53275) | merged | [MM] Simplify _apply_hf_processor_main | `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-09-16 | [#53610](https://github.com/vllm-project/vllm/pull/53610) | merged | [MM] Further cleanup _apply_hf_processor_main | `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-09-28 | [#58239](https://github.com/vllm-project/vllm/pull/58239) | merged | [Mypy] Fix mypy typing for Ultravox and Unlimited-OCR models | `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/baidu/Unlimited-OCR.yaml` |
| 2026-10-22 | [#61946](https://github.com/vllm-project/vllm/pull/61946) | merged | [Bugfix][Model] Fix maximum image token profiling for Unlimited-OCR | `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-10-23 | [#63120](https://github.com/vllm-project/vllm/pull/63120) | merged | [Bugfix] Fix DeepSeek-VL2 cache identity across cropping modes | `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-10-30 | [#64342](https://github.com/vllm-project/vllm/pull/64342) | merged | [CI] Fix mypy multimodels tests folder | `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/config/multimodal.py`, `vllm/model_executor/models/ming_v3_asr.py` |
| 2026-11-04 | [#64016](https://github.com/vllm-project/vllm/pull/64016) | merged | [Model] Add Unlimited-OCR-2 DASH attention support | `vllm/model_executor/models/unlimited_ocr2.py`, `tests/models/multimodal/generation/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-11-06 | [#66046](https://github.com/vllm-project/vllm/pull/66046) | merged | [ROCm][CI] Skip the unlimited OCR tests until the ROCm CK OCR2 DASH updates land | `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py` |
| 2026-11-07 | [#63373](https://github.com/vllm-project/vllm/pull/63373) | merged | [Core] Remove Model Runner V1 | `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`, `tests/models/multimodal/generation/test_unlimited_ocr.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/model_executor/models/unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr2.py`, `vllm/transformers_utils/processors/unlimited_ocr.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-11 | [#66994](https://github.com/vllm-project/vllm/pull/66994) | merged | [CI][Multimodal] Run the Unlimited-OCR-2 preemption test batch-invariant | `tests/models/multimodal/generation/test_unlimited_ocr.py` |
| 2026-11-12 | [#66495](https://github.com/vllm-project/vllm/pull/66495) | merged | [Bugfix][XPU] Remove CUDA-only dependencies from Unlimited-OCR-2 DASH attention | `tests/models/multimodal/generation/test_unlimited_ocr.py`, `.buildkite/intel_jobs/models_multimodal_intel.yaml`, `vllm/v1/attention/ops/dash_attention.py` |
| 2026-11-12 | [#66859](https://github.com/vllm-project/vllm/pull/66859) | merged | [MoE] Replace routed-scale bool flags with a RoutedScaleMode enum | `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-11-12 | [#66638](https://github.com/vllm-project/vllm/pull/66638) | merged | [Bugfix][Multimodal] Cache multi-page Unlimited-OCR-2 requests in the processor cache | `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-11-13 | [#66982](https://github.com/vllm-project/vllm/pull/66982) | merged | [XPU][Test] Skip Unlimited-OCR-2 tests on non-CUDA platforms | `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py` |
| 2026-11-13 | [#61452](https://github.com/vllm-project/vllm/pull/61452) | merged | [Core][KV Cache] Move KV cache allocation policy out of KVCacheSpecs (RFC #42449 part 2) | `tests/v1/attention/test_unlimited_ocr2.py`, `vllm/model_executor/layers/mamba/abstract.py`, `vllm/model_executor/models/whisper_causal.py` |
| 2026-11-13 | [#66473](https://github.com/vllm-project/vllm/pull/66473) | merged | [Bugfix][Multimodal] Domain-separate content digests and caller uuids in mm hashes | `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/multimodal/processing/inputs.py` |
| 2026-11-18 | [#66031](https://github.com/vllm-project/vllm/pull/66031) | merged | [ROCm] Add AITER CK DASH attention for Unlimited-OCR-2 | `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py` |
| 2026-11-19 | [#68254](https://github.com/vllm-project/vllm/pull/68254) | merged | [Bugfix][Multimodal] Turn off the extensible KV cache for Unlimited-OCR-2 | `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/config.py` |
| 2026-11-27 | [#68623](https://github.com/vllm-project/vllm/pull/68623) | merged | [Bugfix][Multimodal] Match multimodal token counts to the processor for Unlimited-OCR, DeepSeek-OCR, MiniCPM-V 4.6 and MiniCPM-OCR | `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-12-06 | [#71947](https://github.com/vllm-project/vllm/pull/71947) | merged | [PP] Unify intermediate tensor specs across the model runner and transports | `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-12-06 | [#72092](https://github.com/vllm-project/vllm/pull/72092) | merged | [Refactor][Models] Remove dead code from modeling files | `vllm/model_executor/models/unlimited_ocr.py` |
| 2026-12-07 | [#71612](https://github.com/vllm-project/vllm/pull/71612) | merged | [MM] Support mm_device_do_normalize for DeepSeek-OCR | `vllm/transformers_utils/processors/unlimited_ocr.py` |

## Per-PR Diff Audit Cards

### PR #46564 - [Model] Support Unlimited OCR

- Link: https://github.com/vllm-project/vllm/pull/46564
- Status/date: merged / 2026-06-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/unlimited_ocr.py`, `vllm/transformers_utils/configs/unlimited_ocr.py`, `vllm/transformers_utils/processors/unlimited_ocr.py`; associated commits `c6741b2ad48a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +1083/-48, 1655 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr.py` added +250/-0 (250 lines); hunks: -0,0 +1,250; symbols: UnlimitedOCRProcessingInfo, get_hf_config, get_hf_processor, get_num_image_tokens, touching `UnlimitedOCRProcessingInfo, get_hf_config, get_hf_processor`; `vllm/transformers_utils/processors/unlimited_ocr.py` added +46/-0 (46 lines); hunks: -0,0 +1,46; symbols: UnlimitedOCRProcessor, tokenize_with_images, touching `UnlimitedOCRProcessor, tokenize_with_images`; `vllm/transformers_utils/configs/unlimited_ocr.py` added +35/-0 (35 lines); hunks: -0,0 +1,35; symbols: UnlimitedOCRConfig, __init__, touching `UnlimitedOCRConfig, __init__`.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr.py` added +250/-0 (250 lines); hunks: -0,0 +1,250; symbols: UnlimitedOCRProcessingInfo, get_hf_config, get_hf_processor, get_num_image_tokens
  - `vllm/transformers_utils/processors/unlimited_ocr.py` added +46/-0 (46 lines); hunks: -0,0 +1,46; symbols: UnlimitedOCRProcessor, tokenize_with_images
  - `vllm/transformers_utils/configs/unlimited_ocr.py` added +35/-0 (35 lines); hunks: -0,0 +1,35; symbols: UnlimitedOCRConfig, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -0,0 +1,250 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Unlimited-OCR model compatible with HuggingFace weights.
+Unlimited-OCR (``baidu/Unlimited-OCR``) shares
+the exact DeepSeek-OCR (gundam, ``base_size=1024`` / ``image_size=640`` / crop)
+vision stack: a DeepEncoder (SAM-ViT-B + CLIP-L) followed by a linear MLP
diff -- vllm/transformers_utils/processors/unlimited_ocr.py
@@ -0,0 +1,46 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Image processor for Unlimited-OCR (baidu/Unlimited-OCR)."""
+from PIL import Image
+from vllm.logger import init_logger
+from vllm.transformers_utils.processors.deepseek_ocr import DeepseekOCRProcessor
diff -- vllm/transformers_utils/configs/unlimited_ocr.py
@@ -0,0 +1,35 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` added +250/-0; `vllm/transformers_utils/processors/unlimited_ocr.py` added +46/-0; `vllm/transformers_utils/configs/unlimited_ocr.py` added +35/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/unlimited_ocr.py`, `vllm/transformers_utils/processors/unlimited_ocr.py`, `vllm/transformers_utils/configs/unlimited_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47102 - Add Triton Backend for Unlimited-OCR R-SWA

- Link: https://github.com/vllm-project/vllm/pull/47102
- Status/date: merged / 2026-07-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/unlimited_ocr.py`; associated commits `1f486d96a173`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +68/-17, 218 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr.py` modified +5/-9 (14 lines); hunks: -21,15 +21,11.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +5/-9 (14 lines); hunks: -21,15 +21,11
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -21,15 +21,11 @@
-recent tokens. We reproduce this (Level 1: full KV cache + custom mask) by
-forcing the language model onto the FlexAttention backend and installing an
-R-SWA ``mask_mod``. FlexAttention is the only backend able to express the
-"global prefix + sliding window" mask; FlashAttention-3 / Triton only support a
-uniform window (and additionally crash or compute incorrectly on this decoder's
-10-head,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +5/-9
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/unlimited_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53275 - [MM] Simplify _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53275
- Status/date: merged / 2026-08-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/unlimited_ocr.py`; associated commits `0b19ebcacd0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 90 files, +1810/-1668, 5614 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -225,7 +225,7 @@ def _cached_apply_hf_processor(; symbols: _cached_apply_hf_processor, touching `_cached_apply_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -225,7 +225,7 @@ def _cached_apply_hf_processor(; symbols: _cached_apply_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -225,7 +225,7 @@ def _cached_apply_hf_processor(
-    ) -> tuple[list[int], MultiModalProcessingInfo, bool]:
+    ) -> MultiModalProcessingInfo:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/unlimited_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53610 - [MM] Further cleanup _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53610
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/unlimited_ocr.py`; associated commits `0b9e018fb941`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 74 files, +1056/-1331, 4358 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -75,7 +75,7; -225,7 +225,7 @@ def _cached_apply_hf_processor(; symbols: _cached_apply_hf_processor, touching `_cached_apply_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -75,7 +75,7; -225,7 +225,7 @@ def _cached_apply_hf_processor(; symbols: _cached_apply_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -75,7 +75,7 @@
-from vllm.multimodal.processing.processor import MultiModalProcessingInfo
+from vllm.multimodal.processing.processor import MultiModalProcessingResult
@@ -225,7 +225,7 @@ def _cached_apply_hf_processor(
-    ) -> MultiModalProcessingInfo:
+    ) -> MultiModalProcessingResult:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/unlimited_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58239 - [Mypy] Fix mypy typing for Ultravox and Unlimited-OCR models

- Link: https://github.com/vllm-project/vllm/pull/58239
- Status/date: merged / 2026-09-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/unlimited_ocr.py`; associated commits `b9e2903b8936`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +36/-27, 186 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr.py` modified +1/-0 (1 lines); hunks: -199,6 +199,7 @@ def get_replacement_unlimited_ocr(item_idx: int):; symbols: get_replacement_unlimited_ocr, touching `get_replacement_unlimited_ocr`.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +1/-0 (1 lines); hunks: -199,6 +199,7 @@ def get_replacement_unlimited_ocr(item_idx: int):; symbols: get_replacement_unlimited_ocr
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -199,6 +199,7 @@ def get_replacement_unlimited_ocr(item_idx: int):
+                assert isinstance(images, ImageProcessorItems)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/unlimited_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/baidu/Unlimited-OCR.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/baidu/Unlimited-OCR.yaml` added +147/-0 (147 lines); hunks: -0,0 +1,147.
- Code diff details:
  - `recipes/models/baidu/Unlimited-OCR.yaml` added +147/-0 (147 lines); hunks: -0,0 +1,147
- Key code excerpts:

```diff
diff -- recipes/models/baidu/Unlimited-OCR.yaml
@@ -0,0 +1,147 @@
+meta:
+  title: "Unlimited-OCR"
+  slug: "unlimited-ocr"
+  provider: "Ernie (Baidu)"
+  description: "Baidu's state-of-the-art document-parsing model with Reference Sliding Window Attention (R-SWA), optimized for full-page OCR and markdown generation."
+  date_added: 2026-06-28
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/baidu/Unlimited-OCR.yaml` added +147/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/baidu/Unlimited-OCR.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #61946 - [Bugfix][Model] Fix maximum image token profiling for Unlimited-OCR

- Link: https://github.com/vllm-project/vllm/pull/61946
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`; associated commits `ded32c3ba7dd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +34/-4, 46 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_unlimited_ocr.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: test_profiling_tokens_cover_all_crop_grids, touching `test_profiling_tokens_cover_all_crop_grids`; `vllm/model_executor/models/unlimited_ocr.py` modified +2/-4 (6 lines); hunks: -162,10 +162,8 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor, touching `get_num_image_tokens, get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor`.
- Code diff details:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: test_profiling_tokens_cover_all_crop_grids
  - `vllm/model_executor/models/unlimited_ocr.py` modified +2/-4 (6 lines); hunks: -162,10 +162,8 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_unlimited_ocr.py
@@ -0,0 +1,32 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from vllm.multimodal import MULTIMODAL_REGISTRY
+from vllm.transformers_utils.processors.deepseek_ocr import calculate_aspect_ratios
+from ...utils import build_model_context
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -162,10 +162,8 @@ def get_num_image_tokens(
-        # With max_crops=32, the widest possible grid is 4×8 (aspect ratio 1:2).
-        # A 2560×5120 image (4×640 × 8×640) selects exactly 4×8=32 tiles and
-        # produces the maximum token count.
-        return ImageSize(width=640 * 4, height=640 * 8)
+        # A vertical grid maximizes both crop count and newline tokens.
+        return ImageSize(width=IMAGE_SIZE, height=IMAGE_SIZE * _UNLIMITED_OCR_MAX_CROPS)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` added +32/-0
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +2/-4
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63120 - [Bugfix] Fix DeepSeek-VL2 cache identity across cropping modes

- Link: https://github.com/vllm-project/vllm/pull/63120
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`; associated commits `23f546eee016`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +299/-2, 397 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +75/-0 (75 lines); hunks: -2,8 +2,14; -30,3 +36,72 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts, test_image_cache_identity_without_cropping, touching `test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts, test_image_cache_identity_without_cropping`; `vllm/model_executor/models/unlimited_ocr.py` modified +23/-1 (24 lines); hunks: -64,7 +64,9; -186,6 +188,9 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_replacement_unlimited_ocr, _get_mm_hashes, _cached_apply_hf_processor, touching `_get_prompt_updates, get_replacement_unlimited_ocr, _get_mm_hashes`.
- Code diff details:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +75/-0 (75 lines); hunks: -2,8 +2,14; -30,3 +36,72 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts, test_image_cache_identity_without_cropping
  - `vllm/model_executor/models/unlimited_ocr.py` modified +23/-1 (24 lines); hunks: -64,7 +64,9; -186,6 +188,9 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_replacement_unlimited_ocr, _get_mm_hashes, _cached_apply_hf_processor
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_unlimited_ocr.py
@@ -2,8 +2,14 @@
+import torch
+from PIL import Image
+from vllm.config import ModelConfig
+from vllm.multimodal.cache import MultiModalProcessorOnlyCache
+from vllm.multimodal.processing.context import TimingContext
+from vllm.multimodal.processing.inputs import ProcessorInputs
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -64,7 +64,9 @@
+from vllm.inputs import MultiModalHashes
+from vllm.multimodal.hasher import MultiModalHasher
@@ -186,6 +188,9 @@ def _get_prompt_updates(
+        mm_kwargs = self.info.ctx.get_merged_mm_kwargs(hf_processor_mm_kwargs)
+        crop_mode = mm_kwargs.get("crop_mode", CROP_MODE)
@@ -203,7 +208,7 @@ def get_replacement_unlimited_ocr(item_idx: int):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +75/-0
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +23/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64342 - [CI] Fix mypy multimodels tests folder

- Link: https://github.com/vllm-project/vllm/pull/64342
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_unlimited_ocr.py`; associated commits `83bae4923f65`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 58 files, +319/-159, 1677 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +3/-0 (3 lines); hunks: -6,6 +6,7; -24,6 +25,7 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts, touching `test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts`; `vllm/config/multimodal.py` modified +7/-7 (14 lines); hunks: -212,31 +212,31 @@ def _merge_mm_processor_kwargs(; symbols: _merge_mm_processor_kwargs, BaseDummyOptions, VideoDummyOptions, ImageDummyOptions, touching `_merge_mm_processor_kwargs, BaseDummyOptions, VideoDummyOptions`; `vllm/model_executor/models/ming_v3_asr.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -441,7 +441,7 @@ def get_speech_to_text_config(; symbols: get_speech_to_text_config, get_generation_prompt, touching `get_speech_to_text_config, get_generation_prompt`; `vllm/model_executor/models/interfaces.py` modified +1/-1 (2 lines); hunks: -736,7 +736,7 @@ class SupportsLoRA(Protocol):; symbols: SupportsLoRA, touching `SupportsLoRA`.
- Code diff details:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +3/-0 (3 lines); hunks: -6,6 +6,7; -24,6 +25,7 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts
  - `vllm/config/multimodal.py` modified +7/-7 (14 lines); hunks: -212,31 +212,31 @@ def _merge_mm_processor_kwargs(; symbols: _merge_mm_processor_kwargs, BaseDummyOptions, VideoDummyOptions, ImageDummyOptions
  - `vllm/model_executor/models/ming_v3_asr.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -441,7 +441,7 @@ def get_speech_to_text_config(; symbols: get_speech_to_text_config, get_generation_prompt
  - `vllm/model_executor/models/interfaces.py` modified +1/-1 (2 lines); hunks: -736,7 +736,7 @@ class SupportsLoRA(Protocol):; symbols: SupportsLoRA
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_unlimited_ocr.py
@@ -6,6 +6,7 @@
+from vllm.model_executor.models.unlimited_ocr import UnlimitedOCRProcessingInfo
@@ -24,6 +25,7 @@ def test_profiling_tokens_cover_all_crop_grids():
+    assert isinstance(mm_processor.info, UnlimitedOCRProcessingInfo)
@@ -48,6 +50,7 @@ def test_image_cache_identity_across_image_counts(use_uuid: bool, use_embeds: bo
+    images: list[torch.Tensor] | list[Image.Image]
diff -- vllm/config/multimodal.py
@@ -212,31 +212,31 @@ def _merge_mm_processor_kwargs(
-    count: int = Field(999, ge=0)
+    count: int = Field(default=999, ge=0)
-    num_frames: int | None = Field(None, gt=0)
-    width: int | None = Field(None, gt=0)
-    height: int | None = Field(None, gt=0)
+    num_frames: int | None = Field(default=None, gt=0)
diff -- vllm/model_executor/models/ming_v3_asr.py
@@ -58,7 +58,7 @@
-from vllm.inputs import MultiModalDataDict, PromptType, TokensPrompt
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +3/-0
  - runtime: `vllm/config/multimodal.py` modified +7/-7; `vllm/model_executor/models/ming_v3_asr.py` modified +2/-2; `vllm/model_executor/models/interfaces.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64016 - [Model] Add Unlimited-OCR-2 DASH attention support

- Link: https://github.com/vllm-project/vllm/pull/64016
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`, `tests/v1/logits_processors/test_unlimited_ocr2_page_guard.py`, `vllm/model_executor/models/unlimited_ocr.py` and 9 files; associated commits `da0b6ac2216e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +4006/-35, 4359 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr2.py` added +341/-0 (341 lines); hunks: -0,0 +1,341; symbols: _force_token, PageCountGuard, __init__, seed_expected_pages, touching `_force_token, PageCountGuard, __init__`; `tests/models/multimodal/generation/test_unlimited_ocr.py` added +337/-0 (337 lines); hunks: -0,0 +1,337; symbols: _attention_class_names, _dash_backends, _prefill_graph_segments, test_unlimited_ocr2_batched_pages, touching `_attention_class_names, _dash_backends, _prefill_graph_segments`; `vllm/model_executor/models/unlimited_ocr.py` modified +221/-10 (231 lines); hunks: -1,6 +1,8; -61,10 +63,26; symbols: UnlimitedOCRProcessingInfo, get_hf_config, _get_max_crops, get_hf_processor, touching `UnlimitedOCRProcessingInfo, get_hf_config, _get_max_crops`; `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +194/-10 (204 lines); hunks: -13,18 +13,59; -40,11 +81,14 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_v2_output_window_reaches_runtime_config, test_v2_dummy_layers_preserve_dash_configuration, test_v2_base_mode_preserves_page_aspect_ratio, test_profiling_tokens_cover_all_crop_grids, touching `test_v2_output_window_reaches_runtime_config, test_v2_dummy_layers_preserve_dash_configuration, test_v2_base_mode_preserves_page_aspect_ratio`.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr2.py` added +341/-0 (341 lines); hunks: -0,0 +1,341; symbols: _force_token, PageCountGuard, __init__, seed_expected_pages
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` added +337/-0 (337 lines); hunks: -0,0 +1,337; symbols: _attention_class_names, _dash_backends, _prefill_graph_segments, test_unlimited_ocr2_batched_pages
  - `vllm/model_executor/models/unlimited_ocr.py` modified +221/-10 (231 lines); hunks: -1,6 +1,8; -61,10 +63,26; symbols: UnlimitedOCRProcessingInfo, get_hf_config, _get_max_crops, get_hf_processor
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +194/-10 (204 lines); hunks: -13,18 +13,59; -40,11 +81,14 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_v2_output_window_reaches_runtime_config, test_v2_dummy_layers_preserve_dash_configuration, test_v2_base_mode_preserves_page_aspect_ratio, test_profiling_tokens_cover_all_crop_grids
  - `vllm/transformers_utils/processors/unlimited_ocr.py` modified +13/-2 (15 lines); hunks: -1,8 +1,8; -44,3 +44,14 @@ def tokenize_with_images(; symbols: tokenize_with_images, UnlimitedOCR2Processor, _prepare_global_view
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr2.py
@@ -0,0 +1,341 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Optional page-count stopping guard for Unlimited-OCR-2."""
+from collections.abc import Mapping
+from typing import Any
+import torch
diff -- tests/models/multimodal/generation/test_unlimited_ocr.py
@@ -0,0 +1,337 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from PIL import Image, ImageDraw, ImageFont
+from vllm import SamplingParams
+from vllm.exceptions import VLLMValidationError
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -1,6 +1,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr2.py` added +341/-0; `vllm/model_executor/models/unlimited_ocr.py` modified +221/-10; `vllm/transformers_utils/processors/unlimited_ocr.py` modified +13/-2; `vllm/transformers_utils/configs/unlimited_ocr.py` modified +3/-0
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` added +337/-0; `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +194/-10; `tests/v1/attention/test_unlimited_ocr2.py` added +762/-0; `tests/v1/logits_processors/test_unlimited_ocr2_page_guard.py` added +415/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`, `tests/v1/logits_processors/test_unlimited_ocr2_page_guard.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66046 - [ROCm][CI] Skip the unlimited OCR tests until the ROCm CK OCR2 DASH updates land

- Link: https://github.com/vllm-project/vllm/pull/66046
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`; associated commits `8af2080e71f7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +20/-0, 90 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +6/-0 (6 lines); hunks: -6,6 +6,12; symbols: _attention_class_names, touching `_attention_class_names`; `tests/v1/attention/test_unlimited_ocr2.py` modified +14/-0 (14 lines); hunks: -10,6 +10,12; -106,6 +112,7 @@ def test_page_filter_excludes_other_page_remote_values():; symbols: test_page_coordinates_continue_across_prompt_and_response, test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets, touching `test_page_coordinates_continue_across_prompt_and_response, test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers`.
- Code diff details:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +6/-0 (6 lines); hunks: -6,6 +6,12; symbols: _attention_class_names
  - `tests/v1/attention/test_unlimited_ocr2.py` modified +14/-0 (14 lines); hunks: -10,6 +10,12; -106,6 +112,7 @@ def test_page_filter_excludes_other_page_remote_values():; symbols: test_page_coordinates_continue_across_prompt_and_response, test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_unlimited_ocr.py
@@ -6,6 +6,12 @@
+from vllm.platforms import current_platform
+# Should be fixed by https://github.com/vllm-project/vllm/pull/66031
+pytestmark = pytest.mark.skipif(
+    current_platform.is_rocm(), reason="Unlimited-OCR-2 DASH attention is CUDA-only"
+)
diff -- tests/v1/attention/test_unlimited_ocr2.py
@@ -10,6 +10,12 @@
+from vllm.platforms import current_platform
+# Should be fixed by https://github.com/vllm-project/vllm/pull/66031
+requires_cuda_dash = pytest.mark.skipif(
+    current_platform.is_rocm(), reason="Unlimited-OCR-2 DASH attention is CUDA-only"
+)
@@ -106,6 +112,7 @@ def test_page_filter_excludes_other_page_remote_values():
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +6/-0; `tests/v1/attention/test_unlimited_ocr2.py` modified +14/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63373 - [Core] Remove Model Runner V1

- Link: https://github.com/vllm-project/vllm/pull/63373
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`; associated commits `aac1b2a4f36e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 435 files, +1693/-40769, 44400 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +5/-13 (18 lines); hunks: -225,21 +225,13 @@ async def test_v2_async_rendering_rejects_bad_layout_and_p...; symbols: test_v2_async_rendering_rejects_bad_layout_and_preserves_image_cache, test_v2_rejects_unsupported_runtime_before_loading, test_v2_preprocessed_features_validate_page_layout_at_admission, touching `test_v2_async_rendering_rejects_bad_layout_and_preserves_image_cache, test_v2_rejects_unsupported_runtime_before_loading, test_v2_preprocessed_features_validate_page_layout_at_admission`; `vllm/model_executor/models/unlimited_ocr.py` modified +0/-11 (11 lines); hunks: -36,15 +36,6; -110,7 +101,6; `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +0/-3 (3 lines); hunks: -62,7 +62,6 @@ def test_unlimited_ocr2_batched_pages(; -213,7 +212,6 @@ def test_unlimited_ocr2_chunked_prefill_under_encoder_pressure(; symbols: test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure, test_unlimited_ocr2_excess_markers_survive_preemption, touching `test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure, test_unlimited_ocr2_excess_markers_survive_preemption`.
- Code diff details:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +5/-13 (18 lines); hunks: -225,21 +225,13 @@ async def test_v2_async_rendering_rejects_bad_layout_and_p...; symbols: test_v2_async_rendering_rejects_bad_layout_and_preserves_image_cache, test_v2_rejects_unsupported_runtime_before_loading, test_v2_preprocessed_features_validate_page_layout_at_admission
  - `vllm/model_executor/models/unlimited_ocr.py` modified +0/-11 (11 lines); hunks: -36,15 +36,6; -110,7 +101,6
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +0/-3 (3 lines); hunks: -62,7 +62,6 @@ def test_unlimited_ocr2_batched_pages(; -213,7 +212,6 @@ def test_unlimited_ocr2_chunked_prefill_under_encoder_pressure(; symbols: test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure, test_unlimited_ocr2_excess_markers_survive_preemption
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_unlimited_ocr.py
@@ -225,21 +225,13 @@ async def test_v2_async_rendering_rejects_bad_layout_and_preserves_image_cache()
-@pytest.mark.parametrize(
-    "env, kwargs, message",
-    [
-        ("0", {}, "requires Model Runner V2"),
-        ("1", {"quantization": "fp8"}, "does not support quantized weights"),
-    ],
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -36,15 +36,6 @@
-To suppress repetition on long documents, use ``NGramPerReqLogitsProcessor`` from
-this module (same request-level processor as DeepSeek-OCR) with::
-    SamplingParams(
-        temperature=0.0,
-        max_tokens=8192,
-        extra_args={"ngram_size": 35, "window_size": 128},
diff -- tests/models/multimodal/generation/test_unlimited_ocr.py
@@ -62,7 +62,6 @@ def test_unlimited_ocr2_batched_pages(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +5/-13; `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +0/-3
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +0/-11
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/models/multimodal/generation/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- Link: https://github.com/vllm-project/vllm/pull/65158
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr2.py`, `vllm/transformers_utils/processors/unlimited_ocr.py`; associated commits `9b9bd049a736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1847 files, +15690/-15306, 84674 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr.py` modified +16/-16 (32 lines); hunks: -4,29 +4,29; -39,18 +39,18; symbols: UnlimitedOCRMultiModalProcessor, touching `UnlimitedOCRMultiModalProcessor`; `vllm/model_executor/models/unlimited_ocr2.py` modified +12/-12 (24 lines); hunks: -188,18 +188,18 @@ def _page_count_guard_kernel(; -211,10 +211,10 @@ class PageCountGuardLogitsProcessor(LogitsProcessor):; symbols: _page_count_guard_kernel, PageCountGuardLogitsProcessor, touching `_page_count_guard_kernel, PageCountGuardLogitsProcessor`; `vllm/transformers_utils/processors/unlimited_ocr.py` modified +3/-3 (6 lines); hunks: -19,11 +19,11 @@ class UnlimitedOCRProcessor(DeepseekOCRProcessor):; symbols: UnlimitedOCRProcessor, touching `UnlimitedOCRProcessor`.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +16/-16 (32 lines); hunks: -4,29 +4,29; -39,18 +39,18; symbols: UnlimitedOCRMultiModalProcessor
  - `vllm/model_executor/models/unlimited_ocr2.py` modified +12/-12 (24 lines); hunks: -188,18 +188,18 @@ def _page_count_guard_kernel(; -211,10 +211,10 @@ class PageCountGuardLogitsProcessor(LogitsProcessor):; symbols: _page_count_guard_kernel, PageCountGuardLogitsProcessor
  - `vllm/transformers_utils/processors/unlimited_ocr.py` modified +3/-3 (6 lines); hunks: -19,11 +19,11 @@ class UnlimitedOCRProcessor(DeepseekOCRProcessor):; symbols: UnlimitedOCRProcessor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -4,29 +4,29 @@
-Unlimited-OCR (``baidu/Unlimited-OCR``) shares
-the exact DeepSeek-OCR (gundam, ``base_size=1024`` / ``image_size=640`` / crop)
+Unlimited-OCR (`baidu/Unlimited-OCR`) shares
+the exact DeepSeek-OCR (gundam, `base_size=1024` / `image_size=640` / crop)
-``first_k_dense_replace=1``) that uses plain multi-head attention
-(``use_mla=False``, ``qk_nope_head_dim == qk_rope_head_dim == 0``) instead of
diff -- vllm/model_executor/models/unlimited_ocr2.py
@@ -188,18 +188,18 @@ def _page_count_guard_kernel(
-    In the multi-page layout (``"<PAGE><image>" * n_pages + "Multi page
-    parsing."``) the model must emit exactly one ``<PAGE>`` marker per prompt
+    In the multi-page layout (`"<PAGE><image>" * n_pages + "Multi page
+    parsing."`) the model must emit exactly one `<PAGE>` marker per prompt
-    the reference ``_uocr_page_count_guard``:
+    the reference `_uocr_page_count_guard`:
diff -- vllm/transformers_utils/processors/unlimited_ocr.py
@@ -19,11 +19,11 @@ class UnlimitedOCRProcessor(DeepseekOCRProcessor):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +16/-16; `vllm/model_executor/models/unlimited_ocr2.py` modified +12/-12; `vllm/transformers_utils/processors/unlimited_ocr.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr2.py`, `vllm/transformers_utils/processors/unlimited_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/baidu/Unlimited-OCR.yaml`, `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`, `tests/v1/logits_processors/test_unlimited_ocr2_page_guard.py` and 10 files; associated commits `1bd28e713bb9`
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

### PR #66994 - [CI][Multimodal] Run the Unlimited-OCR-2 preemption test batch-invariant

- Link: https://github.com/vllm-project/vllm/pull/66994
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_unlimited_ocr.py`; associated commits `f5f451f7d83b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-0, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-0 (2 lines); hunks: -265,6 +265,8 @@ def test_unlimited_ocr2_excess_markers_survive_preemption(; symbols: test_unlimited_ocr2_excess_markers_survive_preemption, touching `test_unlimited_ocr2_excess_markers_survive_preemption`.
- Code diff details:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-0 (2 lines); hunks: -265,6 +265,8 @@ def test_unlimited_ocr2_excess_markers_survive_preemption(; symbols: test_unlimited_ocr2_excess_markers_survive_preemption
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_unlimited_ocr.py
@@ -265,6 +265,8 @@ def test_unlimited_ocr2_excess_markers_survive_preemption(
+    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
+    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66495 - [Bugfix][XPU] Remove CUDA-only dependencies from Unlimited-OCR-2 DASH attention

- Link: https://github.com/vllm-project/vllm/pull/66495
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_unlimited_ocr.py`; associated commits `d838863e2ba9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +24/-12, 109 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +16/-3 (19 lines); hunks: -7,13 +7,24; -56,7 +67,7 @@ def _prefill_graph_segments(worker):; symbols: _attention_class_names, _prefill_graph_segments, test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure, touching `_attention_class_names, _prefill_graph_segments, test_unlimited_ocr2_batched_pages`; `.buildkite/intel_jobs/models_multimodal_intel.yaml` modified +0/-1 (1 lines); hunks: -100,7 +100,6 @@ steps:; `vllm/v1/attention/ops/dash_attention.py` modified +8/-8 (16 lines); hunks: -12,7 +12,7; -50,8 +50,8 @@ def _rope(; symbols: _rope, flash_dash_attention, touching `_rope, flash_dash_attention`.
- Code diff details:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +16/-3 (19 lines); hunks: -7,13 +7,24; -56,7 +67,7 @@ def _prefill_graph_segments(worker):; symbols: _attention_class_names, _prefill_graph_segments, test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure
  - `.buildkite/intel_jobs/models_multimodal_intel.yaml` modified +0/-1 (1 lines); hunks: -100,7 +100,6 @@ steps:
  - `vllm/v1/attention/ops/dash_attention.py` modified +8/-8 (16 lines); hunks: -12,7 +12,7; -50,8 +50,8 @@ def _rope(; symbols: _rope, flash_dash_attention
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_unlimited_ocr.py
@@ -7,13 +7,24 @@
+from vllm.utils.flashinfer import has_flashinfer
+# FlashInfer is CUDA-only; run its cases only where present.
+DASH_BACKENDS = [
+    "FLASH_ATTN",
+    pytest.param(
+        "FLASHINFER",
diff -- .buildkite/intel_jobs/models_multimodal_intel.yaml
@@ -100,7 +100,6 @@ steps:
-      --ignore models/multimodal/generation/test_unlimited_ocr.py
diff -- vllm/v1/attention/ops/dash_attention.py
@@ -12,7 +12,7 @@
-from vllm.triton_utils import tl, triton
+from vllm.triton_utils import tl, tldevice, triton
@@ -50,8 +50,8 @@ def _rope(
-    cos = tl.extra.cuda.libdevice.cos(angle).to(dtype).to(tl.float32)
-    sin = tl.extra.cuda.libdevice.sin(angle).to(dtype).to(tl.float32)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +16/-3
  - runtime: `.buildkite/intel_jobs/models_multimodal_intel.yaml` modified +0/-1; `vllm/v1/attention/ops/dash_attention.py` modified +8/-8
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66859 - [MoE] Replace routed-scale bool flags with a RoutedScaleMode enum

- Link: https://github.com/vllm-project/vllm/pull/66859
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/unlimited_ocr.py`; associated commits `c9c36486c3f7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +139/-73, 657 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr.py` modified +4/-1 (5 lines); hunks: -64,6 +64,7; -325,7 +326,9 @@ def __init__(self, vllm_config: VllmConfig, prefix: str):; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +4/-1 (5 lines); hunks: -64,6 +64,7; -325,7 +326,9 @@ def __init__(self, vllm_config: VllmConfig, prefix: str):; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -64,6 +64,7 @@
+from vllm.model_executor.layers.fused_moe import RoutedScaleMode
@@ -325,7 +326,9 @@ def __init__(self, vllm_config: VllmConfig, prefix: str):
-                apply_routed_scale_to_output=not rocm_aiter_ops.is_fused_moe_enabled(),
+                routed_scale_mode=RoutedScaleMode.ROUTER
+                if rocm_aiter_ops.is_fused_moe_enabled()
+                else RoutedScaleMode.OUTPUT,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/unlimited_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66638 - [Bugfix][Multimodal] Cache multi-page Unlimited-OCR-2 requests in the processor cache

- Link: https://github.com/vllm-project/vllm/pull/66638
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`; associated commits `2a14a5e47782`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +66/-3, 100 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +61/-0 (61 lines); hunks: -13,6 +13,8; -158,6 +160,65 @@ def test_image_cache_identity_without_cropping(kwargs_on_in...; symbols: test_v2_output_window_reaches_runtime_config, test_image_cache_identity_without_cropping, test_v2_multi_page_request_uses_processor_cache, test_v2_partial_cache_hit_matches_uncached_request, touching `test_v2_output_window_reaches_runtime_config, test_image_cache_identity_without_cropping, test_v2_multi_page_request_uses_processor_cache`; `vllm/model_executor/models/unlimited_ocr.py` modified +5/-3 (8 lines); hunks: -197,7 +197,7 @@ def get_image_size_with_most_features(self) -> ImageSize:; -282,11 +282,13 @@ def _cached_apply_hf_processor(; symbols: get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor, _cached_apply_hf_processor, touching `get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor, _cached_apply_hf_processor`.
- Code diff details:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +61/-0 (61 lines); hunks: -13,6 +13,8; -158,6 +160,65 @@ def test_image_cache_identity_without_cropping(kwargs_on_in...; symbols: test_v2_output_window_reaches_runtime_config, test_image_cache_identity_without_cropping, test_v2_multi_page_request_uses_processor_cache, test_v2_partial_cache_hit_matches_uncached_request
  - `vllm/model_executor/models/unlimited_ocr.py` modified +5/-3 (8 lines); hunks: -197,7 +197,7 @@ def get_image_size_with_most_features(self) -> ImageSize:; -282,11 +282,13 @@ def _cached_apply_hf_processor(; symbols: get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor, _cached_apply_hf_processor
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_unlimited_ocr.py
@@ -13,6 +13,8 @@
+from .test_common import _assert_inputs_equal
@@ -158,6 +160,65 @@ def test_image_cache_identity_without_cropping(kwargs_on_init: bool):
+def test_v2_multi_page_request_uses_processor_cache():
+    config = ModelConfig(
+        model="baidu/Unlimited-OCR-2",
+        limit_mm_per_prompt={"image": 2},
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -197,7 +197,7 @@ def get_image_size_with_most_features(self) -> ImageSize:
-    Disables crop mode for multi-image requests (to stay consistent with
+    For v1, disables crop mode for multi-image requests (to stay consistent with
@@ -282,11 +282,13 @@ def _cached_apply_hf_processor(
-        # The processor logic differs for single-image (crop) vs multi-image
+        # For v1, the processor logic differs for single-image (crop) vs multi-image
-        if inputs.mm_data_items.get_count("image", strict=False) > 1:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +61/-0
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +5/-3
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66982 - [XPU][Test] Skip Unlimited-OCR-2 tests on non-CUDA platforms

- Link: https://github.com/vllm-project/vllm/pull/66982
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`; associated commits `cf5cb6ca3383`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +4/-2, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-1 (3 lines); hunks: -11,7 +11,8; `tests/v1/attention/test_unlimited_ocr2.py` modified +2/-1 (3 lines); hunks: -14,7 +14,8.
- Code diff details:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-1 (3 lines); hunks: -11,7 +11,8
  - `tests/v1/attention/test_unlimited_ocr2.py` modified +2/-1 (3 lines); hunks: -14,7 +14,8
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_unlimited_ocr.py
@@ -11,7 +11,8 @@
-    current_platform.is_rocm(), reason="Unlimited-OCR-2 DASH attention is CUDA-only"
+    not current_platform.is_cuda(),
+    reason="Unlimited-OCR-2 DASH attention is CUDA-only",
diff -- tests/v1/attention/test_unlimited_ocr2.py
@@ -14,7 +14,8 @@
-    current_platform.is_rocm(), reason="Unlimited-OCR-2 DASH attention is CUDA-only"
+    not current_platform.is_cuda(),
+    reason="Unlimited-OCR-2 DASH attention is CUDA-only",
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-1; `tests/v1/attention/test_unlimited_ocr2.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61452 - [Core][KV Cache] Move KV cache allocation policy out of KVCacheSpecs (RFC #42449 part 2)

- Link: https://github.com/vllm-project/vllm/pull/61452
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_unlimited_ocr2.py`; associated commits `43c1db8c9f30`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 290 files, +6665/-8195, 32121 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/v1/attention/test_unlimited_ocr2.py` modified +9/-8 (17 lines); hunks: -300,24 +300,25 @@ def decode(cached_summaries=True):; symbols: decode, test_rswa_keeps_input_and_bounds_1000_output_tokens, touching `decode, test_rswa_keeps_input_and_bounds_1000_output_tokens`; `vllm/model_executor/layers/mamba/abstract.py` modified +43/-10 (53 lines); hunks: -13,7 +13,8; -76,11 +77,18 @@ def get_prefill_checkpoint_alignment(self) -> int | None:; symbols: MambaBase, get_prefill_checkpoint_alignment, get_kv_cache_spec, get_kv_cache_checkpoint_alignment, touching `MambaBase, get_prefill_checkpoint_alignment, get_kv_cache_spec`; `vllm/model_executor/models/whisper_causal.py` modified +15/-21 (36 lines); hunks: -38,7 +38,8; -125,7 +126,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, create_whisper_attention_backend_with_block_pooling, __init__, touching `forward, create_whisper_attention_backend_with_block_pooling, __init__`; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +23/-11 (34 lines); hunks: -387,26 +387,26 @@ def prepare_attn(; -718,7 +718,7 @@ def prepare(desc: BatchExecutionDescriptor) -> None:; symbols: prepare_attn, prepare, _agree_across_dp, _init_replay_attn_groups, touching `prepare_attn, prepare, _agree_across_dp`.
- Code diff details:
  - `tests/v1/attention/test_unlimited_ocr2.py` modified +9/-8 (17 lines); hunks: -300,24 +300,25 @@ def decode(cached_summaries=True):; symbols: decode, test_rswa_keeps_input_and_bounds_1000_output_tokens
  - `vllm/model_executor/layers/mamba/abstract.py` modified +43/-10 (53 lines); hunks: -13,7 +13,8; -76,11 +77,18 @@ def get_prefill_checkpoint_alignment(self) -> int | None:; symbols: MambaBase, get_prefill_checkpoint_alignment, get_kv_cache_spec, get_kv_cache_checkpoint_alignment
  - `vllm/model_executor/models/whisper_causal.py` modified +15/-21 (36 lines); hunks: -38,7 +38,8; -125,7 +126,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, create_whisper_attention_backend_with_block_pooling, __init__
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +23/-11 (34 lines); hunks: -387,26 +387,26 @@ def prepare_attn(; -718,7 +718,7 @@ def prepare(desc: BatchExecutionDescriptor) -> None:; symbols: prepare_attn, prepare, _agree_across_dp, _init_replay_attn_groups
  - `vllm/models/kimi_k3/nvidia/gqa_draft.py` modified +19/-15 (34 lines); hunks: -10,7 +10,8; -20,7 +21,7; symbols: _fit_draft_page, GQADraftKVCacheGrouping, get_kv_cache_groups
- Key code excerpts:

```diff
diff -- tests/v1/attention/test_unlimited_ocr2.py
@@ -300,24 +300,25 @@ def decode(cached_summaries=True):
+    from tests.v1.core.utils import new_kv_cache_group
-    from vllm.v1.kv_cache_interface import RSWASpec
+    from vllm.v1.kv_cache_interface import AttentionSpec
-    manager = RSWAManager(
-        RSWASpec(
-            block_size=block_size,
diff -- vllm/model_executor/layers/mamba/abstract.py
@@ -13,7 +13,8 @@
-from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec
+from vllm.v1.core.single_type_kv_cache_manager import MambaManager
+from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MambaSpec
@@ -76,11 +77,18 @@ def get_prefill_checkpoint_alignment(self) -> int | None:
-    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
+    def get_kv_cache_checkpoint_alignment(self, vllm_config: VllmConfig) -> int | None:
diff -- vllm/model_executor/models/whisper_causal.py
@@ -38,7 +38,8 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/v1/attention/test_unlimited_ocr2.py` modified +9/-8
  - runtime: `vllm/model_executor/layers/mamba/abstract.py` modified +43/-10; `vllm/model_executor/models/whisper_causal.py` modified +15/-21; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +23/-11; `vllm/models/kimi_k3/nvidia/gqa_draft.py` modified +19/-15; `vllm/models/inkling/amd/attention.py` modified +12/-15; `vllm/models/inkling/nvidia/attention.py` modified +12/-15
- Risk and verification: The selected diff files include tests in `tests/v1/attention/test_unlimited_ocr2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66473 - [Bugfix][Multimodal] Domain-separate content digests and caller uuids in mm hashes

- Link: https://github.com/vllm-project/vllm/pull/66473
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_unlimited_ocr.py`; associated commits `dfbda4bfc667`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +61/-8, 128 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ def test_image_cache_identity_across_image_counts(; symbols: test_image_cache_identity_across_image_counts, touching `test_image_cache_identity_across_image_counts`; `vllm/multimodal/processing/inputs.py` modified +12/-2 (14 lines); hunks: -16,6 +16,15; -93,7 +102,8 @@ def get_mm_hashes(; symbols: ProcessorInputs, get_mm_hashes, touching `ProcessorInputs, get_mm_hashes`.
- Code diff details:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ def test_image_cache_identity_across_image_counts(; symbols: test_image_cache_identity_across_image_counts
  - `vllm/multimodal/processing/inputs.py` modified +12/-2 (14 lines); hunks: -16,6 +16,15; -93,7 +102,8 @@ def get_mm_hashes(; symbols: ProcessorInputs, get_mm_hashes
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_unlimited_ocr.py
@@ -124,7 +124,7 @@ def test_image_cache_identity_across_image_counts(
-            assert hashes[0] == "image-0"
+            assert hashes[0] == "uuid:image-0"
diff -- vllm/multimodal/processing/inputs.py
@@ -16,6 +16,15 @@
+# Domain tags for multimodal cache keys. Content-addressed digests and
+# caller-chosen UUIDs share one string keyspace downstream
+# (MultiModalProcessorCache, EncoderCacheManager, prefix-cache block keys),
+# so every hash is prefixed with its source domain. Without the tags, a
+# caller could set `uuid` to the content digest of a target media item and
+# poison the cache for later callers that omit `uuid` (see #66422).
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +1/-1
  - runtime: `vllm/multimodal/processing/inputs.py` modified +12/-2
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66031 - [ROCm] Add AITER CK DASH attention for Unlimited-OCR-2

- Link: https://github.com/vllm-project/vllm/pull/66031
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`; associated commits `7c85560a26d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +200/-44, 432 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +18/-15 (33 lines); hunks: -9,21 +9,24; -107,8 +110,8 @@ def test_unlimited_ocr2_batched_pages(; symbols: _attention_class_names, test_unlimited_ocr2_batched_pages, touching `_attention_class_names, test_unlimited_ocr2_batched_pages`; `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +19/-0 (19 lines); hunks: -11,6 +11,7; -345,3 +346,21 @@ def test_v2_preprocessed_features_validate_page_layout_at_a...; symbols: test_v2_preprocessed_features_validate_page_layout_at_admission, test_v2_rocm_defaults_select_aiter_for_dash_and_vision, touching `test_v2_preprocessed_features_validate_page_layout_at_admission, test_v2_rocm_defaults_select_aiter_for_dash_and_vision`; `tests/v1/attention/test_unlimited_ocr2.py` modified +94/-21 (115 lines); hunks: -12,10 +12,18; -107,14 +115,10 @@ def test_page_filter_excludes_other_page_remote_values():; symbols: test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets, test_rswa_keeps_input_and_bounds_1000_output_tokens, touching `test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets`; `vllm/model_executor/models/config.py` modified +17/-4 (21 lines); hunks: -476,6 +476,7 @@ def verify_and_update_model_config(model_config: "ModelConfi...; -522,24 +523,36 @@ def _configure_v2(vllm_config: "VllmConfig") -> None:; symbols: verify_and_update_model_config, _configure_v2, touching `verify_and_update_model_config, _configure_v2`.
- Code diff details:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +18/-15 (33 lines); hunks: -9,21 +9,24; -107,8 +110,8 @@ def test_unlimited_ocr2_batched_pages(; symbols: _attention_class_names, test_unlimited_ocr2_batched_pages
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +19/-0 (19 lines); hunks: -11,6 +11,7; -345,3 +346,21 @@ def test_v2_preprocessed_features_validate_page_layout_at_a...; symbols: test_v2_preprocessed_features_validate_page_layout_at_admission, test_v2_rocm_defaults_select_aiter_for_dash_and_vision
  - `tests/v1/attention/test_unlimited_ocr2.py` modified +94/-21 (115 lines); hunks: -12,10 +12,18; -107,14 +115,10 @@ def test_page_filter_excludes_other_page_remote_values():; symbols: test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets, test_rswa_keeps_input_and_bounds_1000_output_tokens
  - `vllm/model_executor/models/config.py` modified +17/-4 (21 lines); hunks: -476,6 +476,7 @@ def verify_and_update_model_config(model_config: "ModelConfi...; -522,24 +523,36 @@ def _configure_v2(vllm_config: "VllmConfig") -> None:; symbols: verify_and_update_model_config, _configure_v2
  - `.buildkite/test_areas/models_multimodal.yaml` modified +15/-0 (15 lines); hunks: -78,8 +78,23 @@ steps:
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_unlimited_ocr.py
@@ -9,21 +9,24 @@
-# Should be fixed by https://github.com/vllm-project/vllm/pull/66031
-pytestmark = pytest.mark.skipif(
-    not current_platform.is_cuda(),
-    reason="Unlimited-OCR-2 DASH attention is CUDA-only",
+DASH_BACKENDS = (
+    ["ROCM_AITER_FA"]
diff -- tests/models/multimodal/processing/test_unlimited_ocr.py
@@ -11,6 +11,7 @@
+from vllm.platforms import current_platform
@@ -345,3 +346,21 @@ def test_v2_preprocessed_features_validate_page_layout_at_admission():
+@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm AITER CK")
+def test_v2_rocm_defaults_select_aiter_for_dash_and_vision():
+    from vllm.engine.arg_utils import EngineArgs
+    from vllm.v1.attention.backends.registry import AttentionBackendEnum
diff -- tests/v1/attention/test_unlimited_ocr2.py
@@ -12,10 +12,18 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +18/-15; `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +19/-0; `tests/v1/attention/test_unlimited_ocr2.py` modified +94/-21
  - runtime: `vllm/model_executor/models/config.py` modified +17/-4; `.buildkite/test_areas/models_multimodal.yaml` modified +15/-0; `vllm/v1/attention/ops/dash_attention.py` modified +30/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68254 - [Bugfix][Multimodal] Turn off the extensible KV cache for Unlimited-OCR-2

- Link: https://github.com/vllm-project/vllm/pull/68254
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`; associated commits `5173b1d5607a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +47/-0, 68 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +30/-0 (30 lines); hunks: -221,6 +221,36 @@ def test_unlimited_ocr2_batched_pages(; symbols: test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_starts_with_default_kv_cache, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure, touching `test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_starts_with_default_kv_cache, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure`; `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +11/-0 (11 lines); hunks: -25,6 +25,17 @@ def test_v2_output_window_reaches_runtime_config(overrides, e...; symbols: test_v2_output_window_reaches_runtime_config, test_v2_turns_off_requested_extensible_kv_cache, test_v2_dummy_layers_preserve_dash_configuration, touching `test_v2_output_window_reaches_runtime_config, test_v2_turns_off_requested_extensible_kv_cache, test_v2_dummy_layers_preserve_dash_configuration`; `vllm/model_executor/models/config.py` modified +6/-0 (6 lines); hunks: -481,6 +481,12 @@ def _configure_v2(vllm_config: "VllmConfig") -> None:; symbols: _configure_v2, touching `_configure_v2`.
- Code diff details:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +30/-0 (30 lines); hunks: -221,6 +221,36 @@ def test_unlimited_ocr2_batched_pages(; symbols: test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_starts_with_default_kv_cache, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +11/-0 (11 lines); hunks: -25,6 +25,17 @@ def test_v2_output_window_reaches_runtime_config(overrides, e...; symbols: test_v2_output_window_reaches_runtime_config, test_v2_turns_off_requested_extensible_kv_cache, test_v2_dummy_layers_preserve_dash_configuration
  - `vllm/model_executor/models/config.py` modified +6/-0 (6 lines); hunks: -481,6 +481,12 @@ def _configure_v2(vllm_config: "VllmConfig") -> None:; symbols: _configure_v2
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_unlimited_ocr.py
@@ -221,6 +221,36 @@ def test_unlimited_ocr2_batched_pages(
+@pytest.mark.core_model
+def test_unlimited_ocr2_starts_with_default_kv_cache(vllm_runner):
+    image = Image.new("RGB", (1024, 1024), "white")
+    ImageDraw.Draw(image).text(
+        (70, 200),
+        "The access code is ORANGE 2468.",
diff -- tests/models/multimodal/processing/test_unlimited_ocr.py
@@ -25,6 +25,17 @@ def test_v2_output_window_reaches_runtime_config(overrides, expected):
+def test_v2_turns_off_requested_extensible_kv_cache(caplog_vllm):
+    from vllm.engine.arg_utils import EngineArgs
+    config = EngineArgs(
+        model="baidu/Unlimited-OCR-2", enable_extensible_kv_cache=True
+    ).create_engine_config()
+    assert not config.cache_config.enable_extensible_kv_cache
diff -- vllm/model_executor/models/config.py
@@ -481,6 +481,12 @@ def _configure_v2(vllm_config: "VllmConfig") -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +30/-0; `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +11/-0
  - runtime: `vllm/model_executor/models/config.py` modified +6/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68623 - [Bugfix][Multimodal] Match multimodal token counts to the processor for Unlimited-OCR, DeepSeek-OCR, MiniCPM-V 4.6 and MiniCPM-OCR

- Link: https://github.com/vllm-project/vllm/pull/68623
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`; associated commits `3fadb96f1cae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +1497/-116, 2093 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +24/-0 (24 lines); hunks: -172,6 +172,30 @@ def test_image_cache_identity_without_cropping(kwargs_on_in...; symbols: test_image_cache_identity_without_cropping, test_request_crop_kwargs_match_processed_image_tokens, test_v2_multi_page_request_uses_processor_cache, touching `test_image_cache_identity_without_cropping, test_request_crop_kwargs_match_processed_image_tokens, test_v2_multi_page_request_uses_processor_cache`; `vllm/model_executor/models/unlimited_ocr.py` modified +3/-20 (23 lines); hunks: -215,9 +215,6 @@ def _get_prompt_updates(; -229,23 +226,9 @@ def get_replacement_unlimited_ocr(item_idx: int):; symbols: _get_prompt_updates, get_replacement_unlimited_ocr, touching `_get_prompt_updates, get_replacement_unlimited_ocr`.
- Code diff details:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +24/-0 (24 lines); hunks: -172,6 +172,30 @@ def test_image_cache_identity_without_cropping(kwargs_on_in...; symbols: test_image_cache_identity_without_cropping, test_request_crop_kwargs_match_processed_image_tokens, test_v2_multi_page_request_uses_processor_cache
  - `vllm/model_executor/models/unlimited_ocr.py` modified +3/-20 (23 lines); hunks: -215,9 +215,6 @@ def _get_prompt_updates(; -229,23 +226,9 @@ def get_replacement_unlimited_ocr(item_idx: int):; symbols: _get_prompt_updates, get_replacement_unlimited_ocr
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_unlimited_ocr.py
@@ -172,6 +172,30 @@ def test_image_cache_identity_without_cropping(kwargs_on_init: bool):
+@pytest.mark.parametrize("model", ["baidu/Unlimited-OCR", "baidu/Unlimited-OCR-2"])
+@pytest.mark.parametrize("kwargs", [{"max_crops": 4}, {"crop_mode": False}])
+@pytest.mark.parametrize("num_images", [1, 2])
+def test_request_crop_kwargs_match_processed_image_tokens(model, kwargs, num_images):
+    config = ModelConfig(model=model, limit_mm_per_prompt={"image": 2})
+    processor = MULTIMODAL_REGISTRY.create_processor(config)
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -215,9 +215,6 @@ def _get_prompt_updates(
-        mm_kwargs = self.info.ctx.get_merged_mm_kwargs(hf_processor_mm_kwargs)
-        crop_mode = mm_kwargs.get("crop_mode", CROP_MODE)
@@ -229,23 +226,9 @@ def get_replacement_unlimited_ocr(item_idx: int):
-                assert isinstance(images, ImageProcessorItems)
-                size = images.get_image_size(item_idx)
-                # Only v1 disables cropping for multi-image input. Match the
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +24/-0
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +3/-20
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_unlimited_ocr.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71947 - [PP] Unify intermediate tensor specs across the model runner and transports

- Link: https://github.com/vllm-project/vllm/pull/71947
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/unlimited_ocr.py`; associated commits `ca91696c6bf8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +550/-447, 1789 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr.py` modified +6/-1 (7 lines); hunks: -358,8 +358,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +6/-1 (7 lines); hunks: -358,8 +358,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -358,8 +358,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.use_sequence_parallel_moe = (
+            vllm_config.parallel_config.use_sequence_parallel_moe
+        )
-            ["hidden_states", "residual"], self.hidden_size
+            ["hidden_states", "residual"],
+            self.hidden_size,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/unlimited_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72092 - [Refactor][Models] Remove dead code from modeling files

- Link: https://github.com/vllm-project/vllm/pull/72092
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/unlimited_ocr.py`; associated commits `b0372ea0b95e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 130 files, +54/-799, 2348 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -103,6 +103,7; -393,9 +394,8 @@ class UnlimitedOCR2TextForCausalLM(DeepseekV2ForCausalLM):; symbols: UnlimitedOCR2TextForCausalLM, UnlimitedOCRForCausalLM, get_mrope_input_positions, touching `UnlimitedOCR2TextForCausalLM, UnlimitedOCRForCausalLM, get_mrope_input_positions`.
- Code diff details:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -103,6 +103,7; -393,9 +394,8 @@ class UnlimitedOCR2TextForCausalLM(DeepseekV2ForCausalLM):; symbols: UnlimitedOCR2TextForCausalLM, UnlimitedOCRForCausalLM, get_mrope_input_positions
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -103,6 +103,7 @@
+from .interfaces import SupportsMRoPE
@@ -393,9 +394,8 @@ class UnlimitedOCR2TextForCausalLM(DeepseekV2ForCausalLM):
-class UnlimitedOCRForCausalLM(DeepseekOCRForCausalLM):
+class UnlimitedOCRForCausalLM(DeepseekOCRForCausalLM, SupportsMRoPE):
-    supports_mrope = True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/unlimited_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71612 - [MM] Support mm_device_do_normalize for DeepSeek-OCR

- Status/date: merged / 2026-12-07T09:12:42Z

Both Baidu checkpoints use the DeepSeek-OCR vision path. The first Unlimited-OCR processor overrides tokenization to disable cropping for multi-image requests. It now forwards the normalization choice into the shared processor. Unlimited-OCR-2 inherits tokenization and keeps its own aspect-ratio-preserving page preparation. These differences matter when comparing input tensors or timing multiple pages. [Processor overrides](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/transformers_utils/processors/unlimited_ocr.py#L30-L64) · [Model inheritance](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/model_executor/models/unlimited_ocr.py#L399-L406).

```python
cropping=cropping,
do_normalize=do_normalize,
```

The shared model normalizes both global pages and nonempty crop tensors before encoding. The upstream test covers `baidu/Unlimited-OCR` and `baidu/Unlimited-OCR-2`, comparing raw uint8 inputs after the native transform with the host reference. The H200 report gives greedy-token parity for both checkpoints. Its additional encoder-graph result is for DeepSeek-OCR. [Full diff, 295 lines in five files, +87/−10](https://github.com/vllm-project/vllm/pull/71612/files) · [Shared implementation and test details](../deepseek-ocr/README.en.md#pr-71612---mm-support-mm_device_do_normalize-for-deepseek-ocr) · [Upstream runs](https://github.com/vllm-project/vllm/pull/71612).

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
