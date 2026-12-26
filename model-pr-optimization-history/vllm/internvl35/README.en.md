# vLLM InternVL 3.5 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/OpenGVLab/InternVL3_5-8B.yaml` | no retained PR matched this path |
| `tests/models/multimodal/generation_ppl_test/test_internvl.py` | [#71335](https://github.com/vllm-project/vllm/pull/71335), [#72703](https://github.com/vllm-project/vllm/pull/72703) |
| `tests/models/multimodal/pooling/test_intern_vit.py` | no retained PR matched this path |
| `tests/models/multimodal/processing/test_internvl.py` | [#12553](https://github.com/vllm-project/vllm/pull/12553), [#37260](https://github.com/vllm-project/vllm/pull/37260), [#68076](https://github.com/vllm-project/vllm/pull/68076), [#71335](https://github.com/vllm-project/vllm/pull/71335) |
| `vllm/model_executor/models/intern_vit.py` | [#6514](https://github.com/vllm-project/vllm/pull/6514), [#7067](https://github.com/vllm-project/vllm/pull/7067), [#9528](https://github.com/vllm-project/vllm/pull/9528), [#23909](https://github.com/vllm-project/vllm/pull/23909), [#38049](https://github.com/vllm-project/vllm/pull/38049) |
| `vllm/model_executor/models/internvl.py` | [#6514](https://github.com/vllm-project/vllm/pull/6514), [#7067](https://github.com/vllm-project/vllm/pull/7067), [#7164](https://github.com/vllm-project/vllm/pull/7164), [#7860](https://github.com/vllm-project/vllm/pull/7860), [#8201](https://github.com/vllm-project/vllm/pull/8201), [#8250](https://github.com/vllm-project/vllm/pull/8250), [#8299](https://github.com/vllm-project/vllm/pull/8299), [#8375](https://github.com/vllm-project/vllm/pull/8375), [#8614](https://github.com/vllm-project/vllm/pull/8614), [#8946](https://github.com/vllm-project/vllm/pull/8946), [#9351](https://github.com/vllm-project/vllm/pull/9351), [#9528](https://github.com/vllm-project/vllm/pull/9528), ... (32 total) |
| `vllm/transformers_utils/processors/internvl.py` | [#37260](https://github.com/vllm-project/vllm/pull/37260), [#37324](https://github.com/vllm-project/vllm/pull/37324), [#71335](https://github.com/vllm-project/vllm/pull/71335), [#72703](https://github.com/vllm-project/vllm/pull/72703) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 34
- Extra PRs preserved from existing docs: 7
- Total PRs in this document: 41
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2024-07-29 | [#6514](https://github.com/vllm-project/vllm/pull/6514) | merged | [Model] Initialize support for InternVL2 series models | `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/intern_vit.py`, `tests/models/test_internvl.py` |
| 2024-08-03 | [#7067](https://github.com/vllm-project/vllm/pull/7067) | merged | [Model] Refactor and decouple weight loading logic for InternVL2 model | `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/intern_vit.py` |
| 2024-08-07 | [#7164](https://github.com/vllm-project/vllm/pull/7164) | merged | [Bugfix] Fix input processor for InternVL2 model | `vllm/model_executor/models/internvl.py`, `tests/models/test_internvl.py` |
| 2024-09-05 | [#7860](https://github.com/vllm-project/vllm/pull/7860) | merged | Inclusion of InternVLChatModel In PP_SUPPORTED_MODELS(Pipeline Parallelism) | `vllm/model_executor/models/internvl.py` |
| 2024-09-07 | [#8201](https://github.com/vllm-project/vllm/pull/8201) | merged | [Model][VLM] Support multi-images inputs for InternVL2 models | `tests/models/test_internvl.py`, `vllm/model_executor/models/internvl.py` |
| 2024-09-11 | [#8299](https://github.com/vllm-project/vllm/pull/8299) | merged | [Bugfix] Fix InternVL2 vision embeddings process with pipeline parallel | `vllm/model_executor/models/internvl.py` |
| 2024-09-12 | [#8375](https://github.com/vllm-project/vllm/pull/8375) | merged | [Bugfix] Fix InternVL2 inference with various num_patches | `tests/models/test_internvl.py`, `vllm/model_executor/models/internvl.py` |
| 2024-09-25 | [#8250](https://github.com/vllm-project/vllm/pull/8250) | merged | [BugFix] Propagate 'trust_remote_code' setting in internvl and minicpmv | `vllm/model_executor/models/internvl.py` |
| 2024-09-25 | [#8614](https://github.com/vllm-project/vllm/pull/8614) | merged | [VLM][Bugfix] enable internvl running with num_scheduler_steps > 1 | `vllm/model_executor/models/internvl.py` |
| 2024-09-30 | [#8946](https://github.com/vllm-project/vllm/pull/8946) | merged | [Model] Expose InternVL2 max_dynamic_patch as a mm_processor_kwarg | `vllm/model_executor/models/internvl.py` |
| 2024-10-15 | [#9351](https://github.com/vllm-project/vllm/pull/9351) | merged | [Bugfix] Update InternVL input mapper to support image embeds | `vllm/model_executor/models/internvl.py` |
| 2024-10-22 | [#9528](https://github.com/vllm-project/vllm/pull/9528) | merged | [Model][VLM] Initialize support for Mono-InternVL model | `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/intern_vit.py`, `tests/models/decoder_only/vision_language/test_internvl.py` |
| 2024-11-21 | [#10518](https://github.com/vllm-project/vllm/pull/10518) | merged | [Model] Expose `dynamic_image_size` as mm_processor_kwargs for InternVL2 models | `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_internvl.py`, `vllm/model_executor/models/internvl.py` |
| 2024-12-13 | [#11165](https://github.com/vllm-project/vllm/pull/11165) | merged | [V1][VLM] Fix edge case bug for InternVL2 | `vllm/model_executor/models/internvl.py` |
| 2025-02-04 | [#12553](https://github.com/vllm-project/vllm/pull/12553) | merged | [VLM] Merged multi-modal processor for InternVL-based models | `vllm/model_executor/models/internvl.py`, `tests/models/multimodal/processing/test_internvl.py` |
| 2025-03-13 | [#14738](https://github.com/vllm-project/vllm/pull/14738) | merged | [VLM] Support loading InternVideo2.5 models as original InternVLChatModel | `vllm/model_executor/models/internvl.py` |
| 2025-03-20 | [#15086](https://github.com/vllm-project/vllm/pull/15086) | merged | [Bugfix] Fix embedding assignment for InternVL-based models | `vllm/model_executor/models/internvl.py` |
| 2025-05-25 | [#18499](https://github.com/vllm-project/vllm/pull/18499) | merged | [VLM] Initialize video input support for InternVL models | `vllm/model_executor/models/internvl.py` |
| 2025-05-29 | [#18842](https://github.com/vllm-project/vllm/pull/18842) | merged | [LoRA] Add LoRA support for InternVL | `vllm/model_executor/models/internvl.py` |
| 2025-07-29 | [#21684](https://github.com/vllm-project/vllm/pull/21684) | merged | Migrate InternVLImageInputs and InternVLVideoInputs to TensorSchema | `vllm/model_executor/models/internvl.py` |
| 2025-08-26 | [#23658](https://github.com/vllm-project/vllm/pull/23658) | merged | [Model] Enable video support for InternVL3.5 models | `vllm/model_executor/models/internvl.py` |
| 2025-08-27 | [#23742](https://github.com/vllm-project/vllm/pull/23742) | merged | [Model] Enable native HF format InternVL support | `tests/models/multimodal/generation/test_common.py`, `tests/models/registry.py`, `docs/models/supported_models.md` |
| 2025-09-10 | [#24519](https://github.com/vllm-project/vllm/pull/24519) | merged | [Model] Limit CPU threads for image transformations in InternVL to reduce cpu contention. | `vllm/model_executor/models/internvl.py` |
| 2025-09-18 | [#23909](https://github.com/vllm-project/vllm/pull/23909) | merged | [Model] enable data parallel for InternVL vision encoder | `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/internvl.py` |
| 2025-10-03 | [#26153](https://github.com/vllm-project/vllm/pull/26153) | merged | [Model] Use `merge_by_field_config` for MM models (InternVL family) | `vllm/model_executor/models/internvl.py` |
| 2026-01-23 | [#32397](https://github.com/vllm-project/vllm/pull/32397) | merged | [Model] Enable LoRA support for internvl2 | `vllm/model_executor/models/internvl.py` |
| 2026-03-17 | [#37260](https://github.com/vllm-project/vllm/pull/37260) | merged | [1/2] Move InternVL-based processors | `vllm/transformers_utils/processors/internvl.py`, `vllm/model_executor/models/internvl.py`, `tests/models/multimodal/processing/test_internvl.py` |
| 2026-03-18 | [#37324](https://github.com/vllm-project/vllm/pull/37324) | merged | [2/3] Refactor InternVL-based processors | `vllm/transformers_utils/processors/internvl.py`, `vllm/model_executor/models/internvl.py` |
| 2026-03-25 | [#35182](https://github.com/vllm-project/vllm/pull/35182) | merged | [Misc] Reorganize inputs | `vllm/multimodal/inputs.py`, `vllm/entrypoints/pooling/score/serving.py`, `vllm/entrypoints/serve/render/serving.py` |
| 2026-03-26 | [#38049](https://github.com/vllm-project/vllm/pull/38049) | merged | [Model] Add torch.compile support for InternVL vision encoder | `vllm/model_executor/models/intern_vit.py` |
| 2026-04-15 | [#30566](https://github.com/vllm-project/vllm/pull/30566) | merged | Update to transformers v5 | `tests/models/registry.py`, `vllm/model_executor/models/gemma4_mm.py`, `tests/models/multimodal/generation/test_common.py` |
| 2026-04-15 | [#38901](https://github.com/vllm-project/vllm/pull/38901) | merged | refactor hard coded device string in test files under tests/compile tests/quantization tests/models and tests/model_executor | `tests/models/multimodal/pooling/test_intern_vit.py`, `tests/models/multimodal/pooling/test_radio.py`, `tests/models/test_utils.py` |
| 2026-05-19 | [#42347](https://github.com/vllm-project/vllm/pull/42347) | merged | [Perf][4/n] Eliminate various GPU CPU syncs | `vllm/model_executor/models/utils.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/granite_speech.py` |
| 2026-06-04 | [#41759](https://github.com/vllm-project/vllm/pull/41759) | merged | [MM][Perf][CG] Support ViT full CUDA graph for InternVL | `vllm/model_executor/models/internvl.py` |
| 2026-06-12 | [#45129](https://github.com/vllm-project/vllm/pull/45129) | merged | [Model] Remove Mono-InternVL (InternLM2VEForCausalLM) | `vllm/model_executor/models/internvl.py` |
| 2026-06-16 | [#43586](https://github.com/vllm-project/vllm/pull/43586) | merged | [MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR | `vllm/model_executor/models/deepseek_ocr.py`, `docs/design/cuda_graphs_multimodal.md`, `tests/models/multimodal/generation/test_vit_cudagraph.py` |
| 2026-06-18 | [#42727](https://github.com/vllm-project/vllm/pull/42727) | merged | fix(quantization): Fix AWQ dequantize on Intel XPU and refactor AutoAWQ config | `vllm/model_executor/layers/quantization/auto_awq.py`, `vllm/model_executor/layers/quantization/awq.py`, `vllm/model_executor/layers/quantization/moe_wna16.py` |
| 2026-09-08 | [#55779](https://github.com/vllm-project/vllm/pull/55779) | merged | [Bugfix][InternVL] Stop the video parser consuming image_embeds | `vllm/model_executor/models/internvl.py` |
| 2026-11-17 | [#68076](https://github.com/vllm-project/vllm/pull/68076) | merged | [Bugfix][Multimodal] Don't forward image crop kwargs to the InternVL video processor | `vllm/model_executor/models/internvl.py`, `tests/models/multimodal/processing/test_internvl.py` |
| 2026-12-04 | [#71335](https://github.com/vllm-project/vllm/pull/71335) | merged | [MM] Support mm_device_do_normalize for InternVL | `tests/models/multimodal/generation_ppl_test/test_internvl.py`, `tests/models/multimodal/processing/test_internvl.py`, `vllm/model_executor/models/internvl.py` |
| 2026-12-10 | [#72703](https://github.com/vllm-project/vllm/pull/72703) | merged | [MM] Support mm_device_do_normalize for the InternVL family | `tests/models/multimodal/generation_ppl_test/test_internvl.py`, `vllm/transformers_utils/processors/internvl.py` |

## Per-PR Diff Audit Cards

### PR #6514 - [Model] Initialize support for InternVL2 series models

- Link: https://github.com/vllm-project/vllm/pull/6514
- Status/date: merged / 2024-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/internvl.py`; associated commits `7cbd9ec7a9bf`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 14 files, +1042/-6, 1164 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Initialize support for InternVL2 series models"; model line: InternVL 3.5; category: docs/tests/CI; main diff: `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/intern_vit.py`, `tests/models/test_internvl.py`; technical summary: Covers "[Model] Initialize support for InternVL2 series models"; the main implementation surface is `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/intern_vit.py`, `tests/models/test_internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` added +471/-0 (471 lines); hunks: -0,0 +1,471; symbols: InternVLImagePixelInputs, build_transform, find_closest_aspect_ratio, calculate_num_blocks, touching `InternVLImagePixelInputs, build_transform, find_closest_aspect_ratio`; `vllm/model_executor/models/intern_vit.py` added +270/-0 (270 lines); hunks: -0,0 +1,270; symbols: InternVisionEmbeddings, __init__, _get_pos_embed, forward, touching `InternVisionEmbeddings, __init__, _get_pos_embed`; `tests/models/test_internvl.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: InternVLProcessor, __init__, __call__, generate, touching `InternVLProcessor, __init__, __call__`; `vllm/transformers_utils/configs/internvl.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: InternVLChatConfig, __init__, touching `InternVLChatConfig, __init__`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` added +471/-0 (471 lines); hunks: -0,0 +1,471; symbols: InternVLImagePixelInputs, build_transform, find_closest_aspect_ratio, calculate_num_blocks
  - `vllm/model_executor/models/intern_vit.py` added +270/-0 (270 lines); hunks: -0,0 +1,270; symbols: InternVisionEmbeddings, __init__, _get_pos_embed, forward
  - `tests/models/test_internvl.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: InternVLProcessor, __init__, __call__, generate
  - `vllm/transformers_utils/configs/internvl.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: InternVLChatConfig, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -0,0 +1,471 @@
+# adapted from https://huggingface.co/OpenGVLab/InternVL2-4B/blob/main/modeling_internvl_chat.py
+# --------------------------------------------------------
+# InternVL
+# Copyright (c) 2023 OpenGVLab
+# Licensed under The MIT License [see LICENSE for details]
+# --------------------------------------------------------
diff -- vllm/model_executor/models/intern_vit.py
@@ -0,0 +1,270 @@
+# adapted from https://huggingface.co/OpenGVLab/InternVL2-4B/blob/main/modeling_intern_vit.py
+# --------------------------------------------------------
+# InternVL
+# Copyright (c) 2023 OpenGVLab
+# Licensed under The MIT License [see LICENSE for details]
+# --------------------------------------------------------
diff -- tests/models/test_internvl.py
@@ -0,0 +1,201 @@
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` added +471/-0; `vllm/model_executor/models/intern_vit.py` added +270/-0; `vllm/transformers_utils/configs/internvl.py` added +51/-0
  - tests: `tests/models/test_internvl.py` added +201/-0
- Risk and verification: The diff ships test coverage in `tests/models/test_internvl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #7067 - [Model] Refactor and decouple weight loading logic for InternVL2 model

- Link: https://github.com/vllm-project/vllm/pull/7067
- Status/date: merged / 2024-08-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/internvl.py`; associated commits `0c25435daa0a`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +38/-55, 123 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Refactor and decouple weight loading logic for InternVL2 model"; model line: InternVL 3.5; category: model implementation change; main diff: `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/intern_vit.py`; technical summary: Covers "[Model] Refactor and decouple weight loading logic for InternVL2 model"; the main implementation surface is `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/intern_vit.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +28/-54 (82 lines); hunks: -4,6 +4,7; -414,58 +415,31 @@ def sample(; symbols: sample, load_weights, _filter_weights, touching `sample, load_weights, _filter_weights`; `vllm/model_executor/models/intern_vit.py` modified +10/-1 (11 lines); hunks: -4,7 +4,7; -16,6 +16,7; symbols: forward, load_weights, touching `forward, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +28/-54 (82 lines); hunks: -4,6 +4,7; -414,58 +415,31 @@ def sample(; symbols: sample, load_weights, _filter_weights
  - `vllm/model_executor/models/intern_vit.py` modified +10/-1 (11 lines); hunks: -4,7 +4,7; -16,6 +16,7; symbols: forward, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -4,6 +4,7 @@
+import itertools
@@ -414,58 +415,31 @@ def sample(
-    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
-        stacked_params_mapping = [
-            # (param_name, shard_name, shard_id)
-            (".qkv_proj", ".q_proj", "q"),
diff -- vllm/model_executor/models/intern_vit.py
@@ -4,7 +4,7 @@
-from typing import Optional
+from typing import Iterable, Optional, Tuple
@@ -16,6 +16,7 @@
+from vllm.model_executor.model_loader.weight_utils import default_weight_loader
@@ -268,3 +269,11 @@ def forward(
+    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +28/-54; `vllm/model_executor/models/intern_vit.py` modified +10/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7164 - [Bugfix] Fix input processor for InternVL2 model

- Link: https://github.com/vllm-project/vllm/pull/7164
- Status/date: merged / 2024-08-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `b764547616e6`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +73/-34, 211 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix input processor for InternVL2 model"; model line: InternVL 3.5; category: bug fix; main diff: `vllm/model_executor/models/internvl.py`, `tests/models/test_internvl.py`; technical summary: Covers "[Bugfix] Fix input processor for InternVL2 model"; the main implementation surface is `vllm/model_executor/models/internvl.py`, `tests/models/test_internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +54/-30 (84 lines); hunks: -38,9 +38,6; -84,11 +81,9 @@ def find_closest_aspect_ratio(aspect_ratio, target_ratios, wi...; symbols: InternVLImagePixelInputs, find_closest_aspect_ratio, calculate_num_blocks, touching `InternVLImagePixelInputs, find_closest_aspect_ratio, calculate_num_blocks`; `tests/models/test_internvl.py` modified +19/-4 (23 lines); hunks: -5,6 +5,7; -26,10 +27,15; symbols: __init__, __call__, touching `__init__, __call__`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +54/-30 (84 lines); hunks: -38,9 +38,6; -84,11 +81,9 @@ def find_closest_aspect_ratio(aspect_ratio, target_ratios, wi...; symbols: InternVLImagePixelInputs, find_closest_aspect_ratio, calculate_num_blocks
  - `tests/models/test_internvl.py` modified +19/-4 (23 lines); hunks: -5,6 +5,7; -26,10 +27,15; symbols: __init__, __call__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -38,9 +38,6 @@
-MAX_IMAGE_FEATURE_SIZE_WIDTH = 3000
-MAX_IMAGE_FEATURE_SIZE_HEIGHT = 500
@@ -84,11 +81,9 @@ def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height,
-def calculate_num_blocks(orig_width: int,
-                         orig_height: int,
-                         min_num=1,
diff -- tests/models/test_internvl.py
@@ -5,6 +5,7 @@
+from transformers import AutoConfig
@@ -26,10 +27,15 @@
+DOWNLOAD_PATTERN = ["*.json", "*.py", "*.safetensors", "*.txt", "*.model"]
-    snapshot_download("OpenGVLab/InternVL2-1B"),
-    snapshot_download("OpenGVLab/InternVL2-2B"),
-    # snapshot_download("OpenGVLab/InternVL2-4B"),  # broken
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +54/-30
  - tests: `tests/models/test_internvl.py` modified +19/-4
- Risk and verification: The diff ships test coverage in `tests/models/test_internvl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #7860 - Inclusion of InternVLChatModel In PP_SUPPORTED_MODELS(Pipeline Parallelism)

- Link: https://github.com/vllm-project/vllm/pull/7860
- Status/date: merged / 2024-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `8685ba1a1ec0`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +90/-35, 266 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Inclusion of InternVLChatModel In PP_SUPPORTED_MODELS(Pipeline Parallelism)"; model line: InternVL 3.5; category: model support/runtime entry; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "Inclusion of InternVLChatModel In PP_SUPPORTED_MODELS(Pipeline Parallelism)"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +3/-1 (4 lines); hunks: -341,6 +341,8 @@ def __init__(self,; -461,7 +463,7 @@ def forward(; symbols: __init__, pixel_shuffle, forward, touching `__init__, pixel_shuffle, forward`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +3/-1 (4 lines); hunks: -341,6 +341,8 @@ def __init__(self,; -461,7 +463,7 @@ def forward(; symbols: __init__, pixel_shuffle, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -341,6 +341,8 @@ def __init__(self,
+        self.make_empty_intermediate_tensors = (
+            self.language_model.make_empty_intermediate_tensors)
@@ -461,7 +463,7 @@ def forward(
-                                                  None,
+                                                  intermediate_tensors,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +3/-1
- Risk and verification: The diff ships test coverage in `tests/distributed/test_pipeline_parallel.py`, `tests/utils.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #8201 - [Model][VLM] Support multi-images inputs for InternVL2 models

- Link: https://github.com/vllm-project/vllm/pull/8201
- Status/date: merged / 2024-09-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `e807125936a9`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +199/-57, 482 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model][VLM] Support multi-images inputs for InternVL2 models"; model line: InternVL 3.5; category: docs/tests/CI; main diff: `tests/models/test_internvl.py`, `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Model][VLM] Support multi-images inputs for InternVL2 models"; the main implementation surface is `tests/models/test_internvl.py`, `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/test_internvl.py` modified +73/-19 (92 lines); hunks: -1,5 +1,5; -9,7 +9,8; symbols: generate, run_test, __init__, __call__, touching `generate, run_test, __init__`; `vllm/model_executor/models/internvl.py` modified +46/-14 (60 lines); hunks: -5,6 +5,7; -26,6 +27,7; symbols: find_closest_aspect_ratio, calculate_num_blocks, dynamic_preprocess, input_processor_for_internvl, touching `find_closest_aspect_ratio, calculate_num_blocks, dynamic_preprocess`.
- Code diff details:
  - `tests/models/test_internvl.py` modified +73/-19 (92 lines); hunks: -1,5 +1,5; -9,7 +9,8; symbols: generate, run_test, __init__, __call__
  - `vllm/model_executor/models/internvl.py` modified +46/-14 (60 lines); hunks: -5,6 +5,7; -26,6 +27,7; symbols: find_closest_aspect_ratio, calculate_num_blocks, dynamic_preprocess, input_processor_for_internvl
- Key code excerpts:

```diff
diff -- tests/models/test_internvl.py
@@ -1,5 +1,5 @@
-from typing import List, Optional, Tuple, Type
+from typing import List, Optional, Tuple, Type, Union
@@ -9,7 +9,8 @@
-from ..conftest import IMAGE_ASSETS, HfRunner, VllmRunner, _ImageAssets
+from ..conftest import (IMAGE_ASSETS, HfRunner, PromptImageInput, VllmRunner,
+                        _ImageAssets)
diff -- vllm/model_executor/models/internvl.py
@@ -5,6 +5,7 @@
+import re
@@ -26,6 +27,7 @@
+from vllm.utils import is_list_of
@@ -95,8 +97,8 @@ def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height,
-                         max_num: int,
-                         image_size: int) -> Tuple[int, int, int]:
```

- Reviewed files:
  - tests: `tests/models/test_internvl.py` modified +73/-19
  - runtime: `vllm/model_executor/models/internvl.py` modified +46/-14
- Risk and verification: The diff ships test coverage in `tests/models/test_internvl.py`, `tests/models/test_phi3v.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #8299 - [Bugfix] Fix InternVL2 vision embeddings process with pipeline parallel

- Link: https://github.com/vllm-project/vllm/pull/8299
- Status/date: merged / 2024-09-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `1230263e161c`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +10/-3, 48 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix InternVL2 vision embeddings process with pipeline parallel"; model line: InternVL 3.5; category: bug fix; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Bugfix] Fix InternVL2 vision embeddings process with pipeline parallel"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +2/-1 (3 lines); hunks: -17,6 +17,7; -480,7 +481,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +2/-1 (3 lines); hunks: -17,6 +17,7; -480,7 +481,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -17,6 +17,7 @@
+from vllm.distributed import get_pp_group
@@ -480,7 +481,7 @@ def forward(
-        if image_input is not None:
+        if image_input is not None and get_pp_group().is_first_rank:
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +2/-1
- Risk and verification: The diff ships test coverage in `tests/distributed/test_pipeline_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #8375 - [Bugfix] Fix InternVL2 inference with various num_patches

- Link: https://github.com/vllm-project/vllm/pull/8375
- Status/date: merged / 2024-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `e56bf2774158`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +39/-3, 73 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix InternVL2 inference with various num_patches"; model line: InternVL 3.5; category: bug fix; main diff: `tests/models/test_internvl.py`, `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Bugfix] Fix InternVL2 inference with various num_patches"; the main implementation surface is `tests/models/test_internvl.py`, `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/test_internvl.py` modified +35/-0 (35 lines); hunks: -331,6 +331,41 @@ def test_multi_images_models(hf_runner, vllm_runner, image_...; symbols: test_multi_images_models, test_different_num_patches, touching `test_multi_images_models, test_different_num_patches`; `vllm/model_executor/models/internvl.py` modified +4/-3 (7 lines); hunks: -270,14 +270,14 @@ def input_mapper_for_internvl(ctx: InputContext, data: obj...; -449,11 +449,12 @@ def _parse_and_validate_image_input(; symbols: input_mapper_for_internvl, _parse_and_validate_image_input, touching `input_mapper_for_internvl, _parse_and_validate_image_input`.
- Code diff details:
  - `tests/models/test_internvl.py` modified +35/-0 (35 lines); hunks: -331,6 +331,41 @@ def test_multi_images_models(hf_runner, vllm_runner, image_...; symbols: test_multi_images_models, test_different_num_patches
  - `vllm/model_executor/models/internvl.py` modified +4/-3 (7 lines); hunks: -270,14 +270,14 @@ def input_mapper_for_internvl(ctx: InputContext, data: obj...; -449,11 +449,12 @@ def _parse_and_validate_image_input(; symbols: input_mapper_for_internvl, _parse_and_validate_image_input
- Key code excerpts:

```diff
diff -- tests/models/test_internvl.py
@@ -331,6 +331,41 @@ def test_multi_images_models(hf_runner, vllm_runner, image_assets, model,
+@pytest.mark.parametrize("model", ["OpenGVLab/InternVL2-2B"])
+@pytest.mark.parametrize("size_factors", [[0.5, 1.0]])
+@pytest.mark.parametrize("dtype", [target_dtype])
+@pytest.mark.parametrize("max_tokens", [128])
+@pytest.mark.parametrize("num_logprobs", [5])
+@torch.inference_mode()
diff -- vllm/model_executor/models/internvl.py
@@ -270,14 +270,14 @@ def input_mapper_for_internvl(ctx: InputContext, data: object):
+        # we can't stack here because the images may have different num_patches
-        data = torch.stack(data)
@@ -449,11 +449,12 @@ def _parse_and_validate_image_input(
+            # We need to flatten (B, N, P) to (B*N*P),
+            # so we call flatten_bn twice.
-                    flatten_bn(pixel_values, concat=True).flatten(0, 1)),
```

- Reviewed files:
  - tests: `tests/models/test_internvl.py` modified +35/-0
  - runtime: `vllm/model_executor/models/internvl.py` modified +4/-3
- Risk and verification: The diff ships test coverage in `tests/models/test_internvl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #8250 - [BugFix] Propagate 'trust_remote_code' setting in internvl and minicpmv

- Link: https://github.com/vllm-project/vllm/pull/8250
- Status/date: merged / 2024-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `e3dd0692fa2c`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +126/-41, 343 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[BugFix] Propagate 'trust_remote_code' setting in internvl and minicpmv"; model line: InternVL 3.5; category: bug fix; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[BugFix] Propagate 'trust_remote_code' setting in internvl and minicpmv"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +9/-6 (15 lines); hunks: -230,8 +230,9 @@ def input_processor_for_internvl(ctx: InputContext, llm_inpu...; -278,8 +279,9 @@ def input_mapper_for_internvl(ctx: InputContext, data: object):; symbols: input_processor_for_internvl, input_mapper_for_internvl, dummy_data_for_internvl, touching `input_processor_for_internvl, input_mapper_for_internvl, dummy_data_for_internvl`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +9/-6 (15 lines); hunks: -230,8 +230,9 @@ def input_processor_for_internvl(ctx: InputContext, llm_inpu...; -278,8 +279,9 @@ def input_mapper_for_internvl(ctx: InputContext, data: object):; symbols: input_processor_for_internvl, input_mapper_for_internvl, dummy_data_for_internvl
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -230,8 +230,9 @@ def input_processor_for_internvl(ctx: InputContext, llm_inputs: LLMInputs):
-    tokenizer = cached_get_tokenizer(model_config.tokenizer,
-                                     trust_remote_code=True)
+    tokenizer = cached_get_tokenizer(
+        model_config.tokenizer,
+        trust_remote_code=model_config.trust_remote_code)
@@ -278,8 +279,9 @@ def input_mapper_for_internvl(ctx: InputContext, data: object):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +9/-6
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/minicpmv.py`, `vllm/model_executor/models/qwen.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8614 - [VLM][Bugfix] enable internvl running with num_scheduler_steps > 1

- Link: https://github.com/vllm-project/vllm/pull/8614
- Status/date: merged / 2024-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `0c4d2ad5e641`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +6/-1, 21 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[VLM][Bugfix] enable internvl running with num_scheduler_steps > 1"; model line: InternVL 3.5; category: bug fix; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[VLM][Bugfix] enable internvl running with num_scheduler_steps > 1"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +6/-1 (7 lines); hunks: -19,7 +19,7; -376,6 +376,11 @@ def __init__(self,; symbols: __init__, pixel_shuffle, touching `__init__, pixel_shuffle`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +6/-1 (7 lines); hunks: -19,7 +19,7; -376,6 +376,11 @@ def __init__(self,; symbols: __init__, pixel_shuffle
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -19,7 +19,7 @@
-from vllm.model_executor.layers.sampler import SamplerOutput
+from vllm.model_executor.layers.sampler import Sampler, SamplerOutput
@@ -376,6 +376,11 @@ def __init__(self,
+        if hasattr(self.language_model, "sampler"):
+            self.sampler = self.language_model.sampler
+        else:
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8946 - [Model] Expose InternVL2 max_dynamic_patch as a mm_processor_kwarg

- Link: https://github.com/vllm-project/vllm/pull/8946
- Status/date: merged / 2024-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `2ae25f79cf1e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +90/-61, 252 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Expose InternVL2 max_dynamic_patch as a mm_processor_kwarg"; model line: InternVL 3.5; category: model implementation change; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Model] Expose InternVL2 max_dynamic_patch as a mm_processor_kwarg"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +89/-61 (150 lines); hunks: -5,8 +5,9; -122,6 +123,20 @@ def calculate_num_blocks(orig_width: int, orig_height: int,...; symbols: calculate_num_blocks, calculate_num_blocks_wrapper, dynamic_preprocess, image_to_pixel_values, touching `calculate_num_blocks, calculate_num_blocks_wrapper, dynamic_preprocess`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +89/-61 (150 lines); hunks: -5,8 +5,9; -122,6 +123,20 @@ def calculate_num_blocks(orig_width: int, orig_height: int,...; symbols: calculate_num_blocks, calculate_num_blocks_wrapper, dynamic_preprocess, image_to_pixel_values
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -5,8 +5,9 @@
-from typing import (Iterable, List, Literal, Mapping, Optional, Tuple,
-                    TypedDict, Union)
+from functools import partial
+from typing import (Any, Dict, Iterable, List, Literal, Mapping, Optional,
+                    Tuple, TypedDict, Union)
@@ -122,6 +123,20 @@ def calculate_num_blocks(orig_width: int, orig_height: int, min_num: int,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +89/-61
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9351 - [Bugfix] Update InternVL input mapper to support image embeds

- Link: https://github.com/vllm-project/vllm/pull/9351
- Status/date: merged / 2024-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `55e081fbad29`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +2/-0, 9 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Update InternVL input mapper to support image embeds"; model line: InternVL 3.5; category: bug fix; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Bugfix] Update InternVL input mapper to support image embeds"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +2/-0 (2 lines); hunks: -342,6 +342,8 @@ def input_mapper(; symbols: input_mapper, touching `input_mapper`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +2/-0 (2 lines); hunks: -342,6 +342,8 @@ def input_mapper(; symbols: input_mapper
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -342,6 +342,8 @@ def input_mapper(
+        else:
+            return MultiModalInputs({"image_embeds": data})
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9528 - [Model][VLM] Initialize support for Mono-InternVL model

- Link: https://github.com/vllm-project/vllm/pull/9528
- Status/date: merged / 2024-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/internvl.py`; associated commits `bb392ea2d2bf`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +254/-28, 387 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model][VLM] Initialize support for Mono-InternVL model"; model line: InternVL 3.5; category: docs/tests/CI; main diff: `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/intern_vit.py`, `tests/models/decoder_only/vision_language/test_internvl.py`; technical summary: Covers "[Model][VLM] Initialize support for Mono-InternVL model"; the main implementation surface is `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/intern_vit.py`, `tests/models/decoder_only/vision_language/test_internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +42/-19 (61 lines); hunks: -21,7 +21,8; -427,13 +428,9 @@ def __init__(self,; symbols: __init__, sampler, _init_vision_model, _init_mlp1, touching `__init__, sampler, _init_vision_model`; `vllm/model_executor/models/intern_vit.py` modified +31/-0 (31 lines); hunks: -97,6 +97,37 @@ def forward(self, pixel_values: torch.FloatTensor) -> torch.T...; symbols: forward, InternVisionPatchModel, __init__, get_input_embeddings, touching `forward, InternVisionPatchModel, __init__`; `tests/models/decoder_only/vision_language/test_internvl.py` modified +13/-8 (21 lines); hunks: -7,7 +7,6; -19,15 +18,20; symbols: generate, run_awq_test, touching `generate, run_awq_test`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +42/-19 (61 lines); hunks: -21,7 +21,8; -427,13 +428,9 @@ def __init__(self,; symbols: __init__, sampler, _init_vision_model, _init_mlp1
  - `vllm/model_executor/models/intern_vit.py` modified +31/-0 (31 lines); hunks: -97,6 +97,37 @@ def forward(self, pixel_values: torch.FloatTensor) -> torch.T...; symbols: forward, InternVisionPatchModel, __init__, get_input_embeddings
  - `tests/models/decoder_only/vision_language/test_internvl.py` modified +13/-8 (21 lines); hunks: -7,7 +7,6; -19,15 +18,20; symbols: generate, run_awq_test
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -21,7 +21,8 @@
-from vllm.model_executor.models.intern_vit import InternVisionModel
+from vllm.model_executor.models.intern_vit import (InternVisionModel,
+                                                   InternVisionPatchModel)
@@ -427,13 +428,9 @@ def __init__(self,
-        vision_feature_layer = self.select_layer
-        if vision_feature_layer < 0:
diff -- vllm/model_executor/models/intern_vit.py
@@ -97,6 +97,37 @@ def forward(self, pixel_values: torch.FloatTensor) -> torch.Tensor:
+class InternVisionPatchModel(nn.Module):
+    def __init__(self, config: PretrainedConfig):
+        super().__init__()
+        self.config = config
+        self.embeddings = InternVisionEmbeddings(config)
+    def get_input_embeddings(self):
diff -- tests/models/decoder_only/vision_language/test_internvl.py
@@ -7,7 +7,6 @@
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +42/-19; `vllm/model_executor/models/intern_vit.py` modified +31/-0
  - tests: `tests/models/decoder_only/vision_language/test_internvl.py` modified +13/-8
- Risk and verification: The diff ships test coverage in `tests/models/decoder_only/vision_language/test_internvl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #10518 - [Model] Expose `dynamic_image_size` as mm_processor_kwargs for InternVL2 models

- Link: https://github.com/vllm-project/vllm/pull/10518
- Status/date: merged / 2024-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `d5ec121f95f5`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +255/-14, 350 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Expose `dynamic_image_size` as mm_processor_kwargs for InternVL2 models"; model line: InternVL 3.5; category: docs/tests/CI; main diff: `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_internvl.py`, `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Model] Expose `dynamic_image_size` as mm_processor_kwargs for InternVL2 models"; the main implementation surface is `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_internvl.py`, `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_internvl.py` added +206/-0 (206 lines); hunks: -0,0 +1,206; symbols: input_processor_for_internvl, dummy_data_for_internvl, get_max_internvl_image_tokens, test_input_mapper_override, touching `input_processor_for_internvl, dummy_data_for_internvl, get_max_internvl_image_tokens`; `vllm/model_executor/models/internvl.py` modified +49/-14 (63 lines); hunks: -123,8 +123,15 @@ def calculate_num_blocks(orig_width: int, orig_height: int,...; -183,10 +190,17 @@ def image_to_pixel_values(image: Image.Image, input_size:...; symbols: calculate_num_blocks, calculate_num_blocks_wrapper, image_to_pixel_values, image_to_pixel_values_wrapper, touching `calculate_num_blocks, calculate_num_blocks_wrapper, image_to_pixel_values`.
- Code diff details:
  - `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_internvl.py` added +206/-0 (206 lines); hunks: -0,0 +1,206; symbols: input_processor_for_internvl, dummy_data_for_internvl, get_max_internvl_image_tokens, test_input_mapper_override
  - `vllm/model_executor/models/internvl.py` modified +49/-14 (63 lines); hunks: -123,8 +123,15 @@ def calculate_num_blocks(orig_width: int, orig_height: int,...; -183,10 +190,17 @@ def image_to_pixel_values(image: Image.Image, input_size:...; symbols: calculate_num_blocks, calculate_num_blocks_wrapper, image_to_pixel_values, image_to_pixel_values_wrapper
- Key code excerpts:

```diff
diff -- tests/models/decoder_only/vision_language/mm_processor_kwargs/test_internvl.py
@@ -0,0 +1,206 @@
+"""Tests for InternVL's multimodal preprocessing kwargs."""
+from typing import Callable, Optional
+import pytest
+from transformers import AutoTokenizer
+from vllm.inputs import InputContext, token_inputs
+from vllm.multimodal import MultiModalRegistry
diff -- vllm/model_executor/models/internvl.py
@@ -123,8 +123,15 @@ def calculate_num_blocks(orig_width: int, orig_height: int, min_num: int,
-def calculate_num_blocks_wrapper(hf_config: PretrainedConfig,
-                                 max_dynamic_patch: Optional[int] = None):
+def calculate_num_blocks_wrapper(
+    hf_config: PretrainedConfig,
+    max_dynamic_patch: Optional[int] = None,
+    dynamic_image_size: Optional[bool] = None,
```

- Reviewed files:
  - tests: `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_internvl.py` added +206/-0
  - runtime: `vllm/model_executor/models/internvl.py` modified +49/-14
- Risk and verification: The diff ships test coverage in `tests/models/decoder_only/vision_language/mm_processor_kwargs/test_internvl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #11165 - [V1][VLM] Fix edge case bug for InternVL2

- Link: https://github.com/vllm-project/vllm/pull/11165
- Status/date: merged / 2024-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `969da7d70bc0`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +4/-1, 13 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[V1][VLM] Fix edge case bug for InternVL2"; model line: InternVL 3.5; category: bug fix; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[V1][VLM] Fix edge case bug for InternVL2"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +4/-1 (5 lines); hunks: -669,8 +669,11 @@ def _process_image_input(; symbols: _process_image_input, touching `_process_image_input`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +4/-1 (5 lines); hunks: -669,8 +669,11 @@ def _process_image_input(; symbols: _process_image_input
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -669,8 +669,11 @@ def _process_image_input(
+        # Only one image in the current batch
-            image_embeds = image_embeds.unsqueeze(0)
+            image_embeds = image_embeds.view(
+                -1, self.config.text_config.hidden_size).unsqueeze(0)
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12553 - [VLM] Merged multi-modal processor for InternVL-based models

- Link: https://github.com/vllm-project/vllm/pull/12553
- Status/date: merged / 2025-02-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_internvl.py`, `vllm/model_executor/models/internvl.py`; associated commits `d1ca7df84d9f`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 34 files, +1434/-986, 3135 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[VLM] Merged multi-modal processor for InternVL-based models"; model line: InternVL 3.5; category: docs/tests/CI; main diff: `vllm/model_executor/models/internvl.py`, `tests/models/multimodal/processing/test_internvl.py`; technical summary: Covers "[VLM] Merged multi-modal processor for InternVL-based models"; the main implementation surface is `vllm/model_executor/models/internvl.py`, `tests/models/multimodal/processing/test_internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +503/-320 (823 lines); hunks: -6,35 +6,37; -75,22 +77,27 @@ class InternVLImageEmbeddingInputs(TypedDict):; symbols: InternVLImageEmbeddingInputs, build_transform, find_closest_aspect_ratio, touching `InternVLImageEmbeddingInputs, build_transform, find_closest_aspect_ratio`; `tests/models/multimodal/processing/test_internvl.py` modified +32/-175 (207 lines); hunks: -1,207 +1,64; symbols: input_processor_for_internvl, dummy_data_for_internvl, get_max_internvl_image_tokens, test_input_mapper_override, touching `input_processor_for_internvl, dummy_data_for_internvl, get_max_internvl_image_tokens`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +503/-320 (823 lines); hunks: -6,35 +6,37; -75,22 +77,27 @@ class InternVLImageEmbeddingInputs(TypedDict):; symbols: InternVLImageEmbeddingInputs, build_transform, find_closest_aspect_ratio
  - `tests/models/multimodal/processing/test_internvl.py` modified +32/-175 (207 lines); hunks: -1,207 +1,64; symbols: input_processor_for_internvl, dummy_data_for_internvl, get_max_internvl_image_tokens, test_input_mapper_override
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -6,35 +6,37 @@
-import re
-from functools import cached_property, partial
+from abc import ABC, abstractmethod
+from functools import cached_property
-                    TypedDict, Union)
+                    TypedDict, TypeVar, Union)
diff -- tests/models/multimodal/processing/test_internvl.py
@@ -1,207 +1,64 @@
-from typing import Callable, Optional
+from typing import Optional
-from transformers import AutoTokenizer
-from vllm.inputs import InputContext, token_inputs
-from vllm.multimodal import MultiModalRegistry
+from vllm.multimodal import MULTIMODAL_REGISTRY
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +503/-320
  - tests: `tests/models/multimodal/processing/test_internvl.py` modified +32/-175
- Risk and verification: The diff ships test coverage in `tests/models/decoder_only/vision_language/test_h2ovl.py`, `tests/models/decoder_only/vision_language/test_models.py`, `tests/models/decoder_only/vision_language/vlm_utils/model_utils.py`, `tests/models/multimodal/processing/test_common.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14738 - [VLM] Support loading InternVideo2.5 models as original InternVLChatModel

- Link: https://github.com/vllm-project/vllm/pull/14738
- Status/date: merged / 2025-03-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `b1cc4dfef57a`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +10/-3, 26 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[VLM] Support loading InternVideo2.5 models as original InternVLChatModel"; model line: InternVL 3.5; category: model support/runtime entry; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[VLM] Support loading InternVideo2.5 models as original InternVLChatModel"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +8/-1 (9 lines); hunks: -981,5 +981,12 @@ def sample(; symbols: sample, load_weights, touching `sample, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +8/-1 (9 lines); hunks: -981,5 +981,12 @@ def sample(; symbols: sample, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -981,5 +981,12 @@ def sample(
-        loader = AutoWeightsLoader(self)
+        # unused modules appear in OpenGVLab/InternVideo2_5_Chat_8B
+        skip_prefixes = [
+            "action_embed", "temporal_embed", "track_embed",
+            "track_embed_decoder", "box_token", "cg_criterion", "cg_model",
+            "loc_encoder", "loc_decoder", "sam", "temporal_token",
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +8/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15086 - [Bugfix] Fix embedding assignment for InternVL-based models

- Link: https://github.com/vllm-project/vllm/pull/15086
- Status/date: merged / 2025-03-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `ffa443afedd3`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 7 files, +123/-106, 488 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix embedding assignment for InternVL-based models"; model line: InternVL 3.5; category: bug fix; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Bugfix] Fix embedding assignment for InternVL-based models"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +104/-69 (173 lines); hunks: -9,14 +9,13; -36,10 +35,12; symbols: InternVLImagePixelInputs, InternVLImageEmbeddingInputs, image_token_id, get_image_repl_features, touching `InternVLImagePixelInputs, InternVLImageEmbeddingInputs, image_token_id`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +104/-69 (173 lines); hunks: -9,14 +9,13; -36,10 +35,12; symbols: InternVLImagePixelInputs, InternVLImageEmbeddingInputs, image_token_id, get_image_repl_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -9,14 +9,13 @@
-from typing import (List, Literal, Optional, Set, Tuple, TypedDict, TypeVar,
-                    Union)
+from typing import Literal, Optional, Set, Tuple, TypedDict, TypeVar, Union
-from transformers import BatchFeature, PretrainedConfig, TensorType
+from transformers import BatchEncoding, PretrainedConfig, TensorType
@@ -36,10 +35,12 @@
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +104/-69
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/gemma3_mm.py`, `vllm/model_executor/models/h2ovl.py`, `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18499 - [VLM] Initialize video input support for InternVL models

- Link: https://github.com/vllm-project/vllm/pull/18499
- Status/date: merged / 2025-05-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `75f81750f3a9`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 10 files, +596/-62, 940 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[VLM] Initialize video input support for InternVL models"; model line: InternVL 3.5; category: model support/runtime entry; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[VLM] Initialize video input support for InternVL models"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +485/-26 (511 lines); hunks: -8,8 +8,9; -74,6 +75,33 @@ class InternVLImageEmbeddingInputs(TypedDict):; symbols: InternVLImageEmbeddingInputs, InternVLVideoPixelInputs, InternVLVideoEmbeddingInputs, build_transform, touching `InternVLImageEmbeddingInputs, InternVLVideoPixelInputs, InternVLVideoEmbeddingInputs`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +485/-26 (511 lines); hunks: -8,8 +8,9; -74,6 +75,33 @@ class InternVLImageEmbeddingInputs(TypedDict):; symbols: InternVLImageEmbeddingInputs, InternVLVideoPixelInputs, InternVLVideoEmbeddingInputs, build_transform
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -8,8 +8,9 @@
-from typing import Literal, Optional, TypedDict, TypeVar, Union
+from typing import Any, Literal, Optional, TypedDict, TypeVar, Union
+import numpy.typing as npt
@@ -74,6 +75,33 @@ class InternVLImageEmbeddingInputs(TypedDict):
+class InternVLVideoPixelInputs(TypedDict):
+    type: Literal["pixel_values_videos"]
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +485/-26
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_common.py`, `tests/models/multimodal/generation/vlm_utils/model_utils.py`, `tests/models/multimodal/processing/test_common.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18842 - [LoRA] Add LoRA support for InternVL

- Link: https://github.com/vllm-project/vllm/pull/18842
- Status/date: merged / 2025-05-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `34d6c447c4b9`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +23/-2, 50 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[LoRA] Add LoRA support for InternVL"; model line: InternVL 3.5; category: model support/runtime entry; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[LoRA] Add LoRA support for InternVL"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +23/-2 (25 lines); hunks: -22,6 +22,7; -36,7 +37,8; symbols: get_video_replacement_internvl, InternVLChatModel, __init__, load_weights, touching `get_video_replacement_internvl, InternVLChatModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +23/-2 (25 lines); hunks: -22,6 +22,7; -36,7 +37,8; symbols: get_video_replacement_internvl, InternVLChatModel, __init__, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -22,6 +22,7 @@
+from vllm.model_executor.models.module_mapping import MultiModelKeys
@@ -36,7 +37,8 @@
-from .interfaces import MultiModalEmbeddings, SupportsMultiModal, SupportsPP
+from .interfaces import (MultiModalEmbeddings, SupportsLoRA,
+                         SupportsMultiModal, SupportsPP)
@@ -1014,7 +1016,17 @@ def get_video_replacement_internvl(item_idx: int):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +23/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21684 - Migrate InternVLImageInputs and InternVLVideoInputs to TensorSchema

- Link: https://github.com/vllm-project/vllm/pull/21684
- Status/date: merged / 2025-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `f1e2c095ecee`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +49/-62, 184 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Migrate InternVLImageInputs and InternVLVideoInputs to TensorSchema"; model line: InternVL 3.5; category: model implementation change; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "Migrate InternVLImageInputs and InternVLVideoInputs to TensorSchema"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +49/-62 (111 lines); hunks: -9,7 +9,7; -37,6 +37,7; symbols: InternVLImagePixelInputs, InternVLImageEmbeddingInputs, InternVLVideoPixelInputs, touching `InternVLImagePixelInputs, InternVLImageEmbeddingInputs, InternVLVideoPixelInputs`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +49/-62 (111 lines); hunks: -9,7 +9,7; -37,6 +37,7; symbols: InternVLImagePixelInputs, InternVLImageEmbeddingInputs, InternVLVideoPixelInputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -9,7 +9,7 @@
-from typing import Any, Literal, Optional, TypedDict, TypeVar, Union
+from typing import Annotated, Any, Literal, Optional, TypeVar, Union
@@ -37,6 +37,7 @@
+from vllm.utils.tensor_schema import TensorSchema, TensorShape
@@ -51,54 +52,60 @@
-class InternVLImagePixelInputs(TypedDict):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +49/-62
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23658 - [Model] Enable video support for InternVL3.5 models

- Link: https://github.com/vllm-project/vllm/pull/23658
- Status/date: merged / 2025-08-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `9816b81f5f9f`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +22/-7, 71 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Enable video support for InternVL3.5 models"; model line: InternVL 3.5; category: model support/runtime entry; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Model] Enable video support for InternVL3.5 models"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +7/-3 (10 lines); hunks: -855,9 +855,13 @@ def get_supported_mm_limits(self):; symbols: get_supported_mm_limits, get_video_token, get_num_frames_with_most_features, touching `get_supported_mm_limits, get_video_token, get_num_frames_with_most_features`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +7/-3 (10 lines); hunks: -855,9 +855,13 @@ def get_supported_mm_limits(self):; symbols: get_supported_mm_limits, get_video_token, get_num_frames_with_most_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -855,9 +855,13 @@ def get_supported_mm_limits(self):
-        if text_model_type == "qwen2":
-            return "<|video_pad|>"
-        return None
+        video_token_map = {
+            "qwen2": "<|video_pad|>",
+            "qwen3": "<|video_pad|>",
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +7/-3
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/processing/test_common.py`, `tests/models/multimodal/processing/test_tensor_schema.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23742 - [Model] Enable native HF format InternVL support

- Link: https://github.com/vllm-project/vllm/pull/23742
- Status/date: merged / 2025-08-27
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +18/-16, 76 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Enable native HF format InternVL support"; model line: InternVL 3.5; category: docs/tests/CI; main diff: `tests/models/multimodal/generation/test_common.py`, `tests/models/registry.py`, `docs/models/supported_models.md`; technical summary: Covers "[Model] Enable native HF format InternVL support"; the main implementation surface is `tests/models/multimodal/generation/test_common.py`, `tests/models/registry.py`, `docs/models/supported_models.md`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/multimodal/generation/test_common.py` modified +14/-15 (29 lines); hunks: -222,21 +222,6; -461,6 +446,20; `tests/models/registry.py` modified +2/-1 (3 lines); hunks: -429,6 +429,7 @@ def check_available_online(; -584,7 +585,7 @@ def check_available_online(; symbols: check_available_online, touching `check_available_online`; `docs/models/supported_models.md` modified +1/-0 (1 lines); hunks: -629,6 +629,7 @@ These models primarily accept the [`LLM.generate`](./generat...; `vllm/model_executor/models/registry.py` modified +1/-0 (1 lines); hunks: -217,6 +217,7.
- Code diff details:
  - `tests/models/multimodal/generation/test_common.py` modified +14/-15 (29 lines); hunks: -222,21 +222,6; -461,6 +446,20
  - `tests/models/registry.py` modified +2/-1 (3 lines); hunks: -429,6 +429,7 @@ def check_available_online(; -584,7 +585,7 @@ def check_available_online(; symbols: check_available_online
  - `docs/models/supported_models.md` modified +1/-0 (1 lines); hunks: -629,6 +629,7 @@ These models primarily accept the [`LLM.generate`](./generat...
  - `vllm/model_executor/models/registry.py` modified +1/-0 (1 lines); hunks: -217,6 +217,7
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_common.py
@@ -222,21 +222,6 @@
-    # Check "auto" with fallback to transformers
-    "internvl-transformers": VLMTestInfo(
-        models=["OpenGVLab/InternVL3-1B-hf"],
-        test_type=(VLMTestType.IMAGE, VLMTestType.MULTI_IMAGE),
-        prompt_formatter=lambda img_prompt: f"<|im_start|>User\n{img_prompt}<|im_end|>\n<|im_start|>Assistant\n", # noqa: E501
-        img_idx_to_prompt=lambda idx: "<IMG_CONTEXT>",
diff -- tests/models/registry.py
@@ -429,6 +429,7 @@ def check_available_online(
+    "InternVLForConditionalGeneration": _HfExamplesInfo("OpenGVLab/InternVL3-1B-hf"),    # noqa: E501
@@ -584,7 +585,7 @@ def check_available_online(
-    "TransformersForMultimodalLM": _HfExamplesInfo("OpenGVLab/InternVL3-1B-hf"),
+    "TransformersForMultimodalLM": _HfExamplesInfo("BAAI/Emu3-Chat-hf"),
diff -- docs/models/supported_models.md
@@ -629,6 +629,7 @@ These models primarily accept the [`LLM.generate`](./generative_models.md#llmgen
+| `InternVLForConditionalGeneration` | InternVL 3.0 (HF format) | T + I<sup>E+</sup> + V<sup>E+</sup> | `OpenGVLab/InternVL3-1B-hf`, etc. | ✅︎ | ✅︎ | ✅︎ |
diff -- vllm/model_executor/models/registry.py
```

- Reviewed files:
  - tests: `tests/models/multimodal/generation/test_common.py` modified +14/-15; `tests/models/registry.py` modified +2/-1
  - docs: `docs/models/supported_models.md` modified +1/-0
  - runtime: `vllm/model_executor/models/registry.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_common.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #24519 - [Model] Limit CPU threads for image transformations in InternVL to reduce cpu contention.

- Link: https://github.com/vllm-project/vllm/pull/24519
- Status/date: merged / 2025-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `267c80d31f6b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +16/-1, 44 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Limit CPU threads for image transformations in InternVL to reduce cpu contention."; model line: InternVL 3.5; category: model implementation change; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Model] Limit CPU threads for image transformations in InternVL to reduce cpu contention."; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +16/-1 (17 lines); hunks: -7,6 +7,7; -37,6 +38,7; symbols: InternVLVideoEmbeddingInputs, build_transform, apply, touching `InternVLVideoEmbeddingInputs, build_transform, apply`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +16/-1 (17 lines); hunks: -7,6 +7,7; -37,6 +38,7; symbols: InternVLVideoEmbeddingInputs, build_transform, apply
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -7,6 +7,7 @@
+import os
@@ -37,6 +38,7 @@
+from vllm.utils import set_default_torch_num_threads
@@ -115,13 +117,26 @@ class InternVLVideoEmbeddingInputs(TensorSchema):
-    return T.Compose([
+    transform = T.Compose([
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +16/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23909 - [Model] enable data parallel for InternVL vision encoder

- Link: https://github.com/vllm-project/vllm/pull/23909
- Status/date: merged / 2025-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/internvl.py`; associated commits `52bc9d5b3edb`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +80/-33, 262 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] enable data parallel for InternVL vision encoder"; model line: InternVL 3.5; category: model support/runtime entry; main diff: `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Model] enable data parallel for InternVL vision encoder"; the main implementation surface is `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/intern_vit.py` modified +75/-32 (107 lines); hunks: -25,9 +25,11; -137,6 +139,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `vllm/model_executor/models/internvl.py` modified +4/-1 (5 lines); hunks: -1020,6 +1020,8 @@ def get_video_replacement_internvl(item_idx: int):; -1038,6 +1040,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: get_video_replacement_internvl, InternVLChatModel, get_placeholder_str, __init__, touching `get_video_replacement_internvl, InternVLChatModel, get_placeholder_str`.
- Code diff details:
  - `vllm/model_executor/models/intern_vit.py` modified +75/-32 (107 lines); hunks: -25,9 +25,11; -137,6 +139,7 @@ def __init__(; symbols: __init__, forward
  - `vllm/model_executor/models/internvl.py` modified +4/-1 (5 lines); hunks: -1020,6 +1020,8 @@ def get_video_replacement_internvl(item_idx: int):; -1038,6 +1040,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: get_video_replacement_internvl, InternVLChatModel, get_placeholder_str, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/intern_vit.py
@@ -25,9 +25,11 @@
+                                               ReplicatedLinear,
+from vllm.multimodal.utils import run_dp_sharded_vision_model
@@ -137,6 +139,7 @@ def __init__(
+        use_data_parallel: bool = False,
@@ -150,23 +153,34 @@ def __init__(
-        self.tp_size = get_tensor_model_parallel_world_size()
diff -- vllm/model_executor/models/internvl.py
@@ -1020,6 +1020,8 @@ def get_video_replacement_internvl(item_idx: int):
+    supports_encoder_tp_data = True
@@ -1038,6 +1040,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
+        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
@@ -1105,7 +1108,7 @@ def _init_vision_model(
-            )
+                use_data_parallel=self.use_data_parallel)
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/intern_vit.py` modified +75/-32; `vllm/model_executor/models/internvl.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26153 - [Model] Use `merge_by_field_config` for MM models (InternVL family)

- Link: https://github.com/vllm-project/vllm/pull/26153
- Status/date: merged / 2025-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `f9a8084e4879`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +84/-182, 785 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Use `merge_by_field_config` for MM models (InternVL family)"; model line: InternVL 3.5; category: model implementation change; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Model] Use `merge_by_field_config` for MM models (InternVL family)"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +27/-54 (81 lines); hunks: -17,7 +17,7; -28,7 +28,7; symbols: _preprocess_image, __call__, InternVLProcessor, _preprocess_video, touching `_preprocess_image, __call__, InternVLProcessor`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +27/-54 (81 lines); hunks: -17,7 +17,7; -28,7 +28,7; symbols: _preprocess_image, __call__, InternVLProcessor, _preprocess_video
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -17,7 +17,7 @@
-from transformers import BatchEncoding, PretrainedConfig, TensorType
+from transformers import BatchFeature, PretrainedConfig, TensorType
@@ -28,7 +28,7 @@
-                                    MultiModalKwargsItems, NestedTensors)
+                                    MultiModalKwargsItems)
@@ -42,8 +42,7 @@
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +27/-54
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns1.py`, `vllm/model_executor/models/internvl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32397 - [Model] Enable LoRA support for internvl2

- Link: https://github.com/vllm-project/vllm/pull/32397
- Status/date: merged / 2026-01-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `fec9da0af48d`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +16/-3, 30 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Enable LoRA support for internvl2"; model line: InternVL 3.5; category: model support/runtime entry; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Model] Enable LoRA support for internvl2"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +16/-3 (19 lines); hunks: -1086,9 +1086,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -1430,3 +1429,17 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: __init__, get_mm_mapping, get_num_mm_encoder_tokens, get_num_mm_connector_tokens, touching `__init__, get_mm_mapping, get_num_mm_encoder_tokens`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +16/-3 (19 lines); hunks: -1086,9 +1086,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -1430,3 +1429,17 @@ def get_mm_mapping(self) -> MultiModelKeys:; symbols: __init__, get_mm_mapping, get_num_mm_encoder_tokens, get_num_mm_connector_tokens
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -1086,9 +1086,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        self.num_image_token = int(
-            (image_size // patch_size) ** 2 * (config.downsample_ratio**2)
-        )
+        self.patch_tokens = (image_size // patch_size) ** 2
+        self.num_image_token = int(self.patch_tokens * (config.downsample_ratio**2))
@@ -1430,3 +1429,17 @@ def get_mm_mapping(self) -> MultiModelKeys:
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +16/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37260 - [1/2] Move InternVL-based processors

- Link: https://github.com/vllm-project/vllm/pull/37260
- Status/date: merged / 2026-03-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_internvl.py`, `vllm/model_executor/models/internvl.py`, `vllm/transformers_utils/processors/internvl.py`; associated commits `f34032433573`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 20 files, +3252/-3099, 6681 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[1/2] Move InternVL-based processors"; model line: InternVL 3.5; category: docs/tests/CI; main diff: `vllm/transformers_utils/processors/internvl.py`, `vllm/model_executor/models/internvl.py`, `tests/models/multimodal/processing/test_internvl.py`; technical summary: Covers "[1/2] Move InternVL-based processors"; the main implementation surface is `vllm/transformers_utils/processors/internvl.py`, `vllm/model_executor/models/internvl.py`, `tests/models/multimodal/processing/test_internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/transformers_utils/processors/internvl.py` added +603/-0 (603 lines); hunks: -0,0 +1,603; symbols: build_transform, find_closest_aspect_ratio, resolve_internvl_min_max_num, get_internvl_target_ratios, touching `build_transform, find_closest_aspect_ratio, resolve_internvl_min_max_num`; `vllm/model_executor/models/internvl.py` modified +7/-578 (585 lines); hunks: -7,16 +7,13; -28,7 +25,6; symbols: InternVLImagePixelInputs, InternVLVideoEmbeddingInputs, build_transform, find_closest_aspect_ratio, touching `InternVLImagePixelInputs, InternVLVideoEmbeddingInputs, build_transform`; `tests/models/multimodal/processing/test_internvl.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7 @@ def _get_expected_num_patches(; symbols: _get_expected_num_patches, touching `_get_expected_num_patches`.
- Code diff details:
  - `vllm/transformers_utils/processors/internvl.py` added +603/-0 (603 lines); hunks: -0,0 +1,603; symbols: build_transform, find_closest_aspect_ratio, resolve_internvl_min_max_num, get_internvl_target_ratios
  - `vllm/model_executor/models/internvl.py` modified +7/-578 (585 lines); hunks: -7,16 +7,13; -28,7 +25,6; symbols: InternVLImagePixelInputs, InternVLVideoEmbeddingInputs, build_transform, find_closest_aspect_ratio
  - `tests/models/multimodal/processing/test_internvl.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7 @@ def _get_expected_num_patches(; symbols: _get_expected_num_patches
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/internvl.py
@@ -0,0 +1,603 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# adapted from https://huggingface.co/OpenGVLab/InternVL2-4B/blob/main/modeling_internvl_chat.py
+# --------------------------------------------------------
+# InternVL
+# Copyright (c) 2023 OpenGVLab
diff -- vllm/model_executor/models/internvl.py
@@ -7,16 +7,13 @@
-from abc import ABC, abstractmethod
+from abc import abstractmethod
-from typing import Annotated, Any, Literal, TypeAlias, TypeVar
+from typing import Annotated, Literal, TypeAlias, TypeVar
-import numpy.typing as npt
-import torchvision.transforms as T
diff -- tests/models/multimodal/processing/test_internvl.py
@@ -23,7 +23,7 @@ def _get_expected_num_patches(
```

- Reviewed files:
  - runtime: `vllm/transformers_utils/processors/internvl.py` added +603/-0; `vllm/model_executor/models/internvl.py` modified +7/-578
  - tests: `tests/models/multimodal/processing/test_internvl.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/processing/test_h2ovl.py`, `tests/models/multimodal/processing/test_internvl.py`, `tests/models/multimodal/processing/test_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37324 - [2/3] Refactor InternVL-based processors

- Link: https://github.com/vllm-project/vllm/pull/37324
- Status/date: merged / 2026-03-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`, `vllm/transformers_utils/processors/internvl.py`; associated commits `99267c23ca51`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 18 files, +762/-1146, 2597 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[2/3] Refactor InternVL-based processors"; model line: InternVL 3.5; category: model implementation change; main diff: `vllm/transformers_utils/processors/internvl.py`, `vllm/model_executor/models/internvl.py`; technical summary: Covers "[2/3] Refactor InternVL-based processors"; the main implementation surface is `vllm/transformers_utils/processors/internvl.py`, `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/transformers_utils/processors/internvl.py` modified +233/-273 (506 lines); hunks: -7,24 +7,17; -33,7 +26,7; symbols: build_transform, video_to_pixel_values_internvl, BaseInternVLProcessor, InternVLImageProcessor, touching `build_transform, video_to_pixel_values_internvl, BaseInternVLProcessor`; `vllm/model_executor/models/internvl.py` modified +85/-46 (131 lines); hunks: -9,6 +9,7; -45,8 +46,9; symbols: BaseInternVLProcessingInfo, get_hf_processor, get_supported_mm_limits, get_num_image_tokens, touching `BaseInternVLProcessingInfo, get_hf_processor, get_supported_mm_limits`.
- Code diff details:
  - `vllm/transformers_utils/processors/internvl.py` modified +233/-273 (506 lines); hunks: -7,24 +7,17; -33,7 +26,7; symbols: build_transform, video_to_pixel_values_internvl, BaseInternVLProcessor, InternVLImageProcessor
  - `vllm/model_executor/models/internvl.py` modified +85/-46 (131 lines); hunks: -9,6 +9,7; -45,8 +46,9; symbols: BaseInternVLProcessingInfo, get_hf_processor, get_supported_mm_limits, get_num_image_tokens
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/internvl.py
@@ -7,24 +7,17 @@
-from abc import ABC, abstractmethod
-from typing import Any, TypeVar
-from transformers import BatchFeature, PretrainedConfig, TensorType
+from transformers import BatchFeature, TensorType
+from transformers.processing_utils import ProcessorMixin
-from vllm.tokenizers import TokenizerLike
diff -- vllm/model_executor/models/internvl.py
@@ -9,6 +9,7 @@
+from functools import cached_property
@@ -45,8 +46,9 @@
-    BaseInternVLProcessor,
+    InternVLImageProcessor,
+    InternVLVideoProcessor,
@@ -123,7 +125,7 @@ class BaseInternVLProcessingInfo(BaseProcessingInfo):
```

- Reviewed files:
  - runtime: `vllm/transformers_utils/processors/internvl.py` modified +233/-273; `vllm/model_executor/models/internvl.py` modified +85/-46
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/vlm_utils/model_utils.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35182 - [Misc] Reorganize inputs

- Link: https://github.com/vllm-project/vllm/pull/35182
- Status/date: merged / 2026-03-25
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 142 files, +1212/-1342, 6002 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Misc] Reorganize inputs"; model line: InternVL 3.5; category: model implementation change; main diff: `vllm/multimodal/inputs.py`, `vllm/entrypoints/pooling/score/serving.py`, `vllm/entrypoints/serve/render/serving.py`; technical summary: Covers "[Misc] Reorganize inputs"; the main implementation surface is `vllm/multimodal/inputs.py`, `vllm/entrypoints/pooling/score/serving.py`, `vllm/entrypoints/serve/render/serving.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/multimodal/inputs.py` modified +2/-162 (164 lines); hunks: -15,12 +15,11; -32,14 +31,9; symbols: VisionChunkImage, VisionChunkVideo, MultiModalDataBuiltins, PlaceholderRange, touching `VisionChunkImage, VisionChunkVideo, MultiModalDataBuiltins`; `vllm/entrypoints/pooling/score/serving.py` modified +36/-45 (81 lines); hunks: -35,7 +35,7; -110,12 +110,12 @@ async def _embedding_score(; symbols: _embedding_score, _preprocess_late_interaction_item, touching `_embedding_score, _preprocess_late_interaction_item`; `vllm/entrypoints/serve/render/serving.py` modified +38/-37 (75 lines); hunks: -34,9 +34,15; -127,22 +133,22 @@ async def render_chat_request(; symbols: render_chat_request, render_chat, touching `render_chat_request, render_chat`; `vllm/entrypoints/openai/responses/serving.py` modified +22/-26 (48 lines); hunks: -110,7 +110,7; -269,10 +269,10 @@ def __init__(; symbols: __init__, _validate_generator_input, create_responses, touching `__init__, _validate_generator_input, create_responses`.
- Code diff details:
  - `vllm/multimodal/inputs.py` modified +2/-162 (164 lines); hunks: -15,12 +15,11; -32,14 +31,9; symbols: VisionChunkImage, VisionChunkVideo, MultiModalDataBuiltins, PlaceholderRange
  - `vllm/entrypoints/pooling/score/serving.py` modified +36/-45 (81 lines); hunks: -35,7 +35,7; -110,12 +110,12 @@ async def _embedding_score(; symbols: _embedding_score, _preprocess_late_interaction_item
  - `vllm/entrypoints/serve/render/serving.py` modified +38/-37 (75 lines); hunks: -34,9 +34,15; -127,22 +133,22 @@ async def render_chat_request(; symbols: render_chat_request, render_chat
  - `vllm/entrypoints/openai/responses/serving.py` modified +22/-26 (48 lines); hunks: -110,7 +110,7; -269,10 +269,10 @@ def __init__(; symbols: __init__, _validate_generator_input, create_responses
  - `vllm/entrypoints/llm.py` modified +22/-22 (44 lines); hunks: -57,9 +57,9; -584,7 +584,7 @@ def wait_for_completion(; symbols: wait_for_completion, _resolve_mm_lora, beam_search
- Key code excerpts:

```diff
diff -- vllm/multimodal/inputs.py
@@ -15,12 +15,11 @@
-    final,
-from typing_extensions import NotRequired, TypeVar
+from typing_extensions import TypeVar
@@ -32,14 +31,9 @@
-    from vllm.inputs.data import _InputOptions
-    _InputOptions = dict
diff -- vllm/entrypoints/pooling/score/serving.py
@@ -35,7 +35,7 @@
-from vllm.inputs.data import ProcessorInputs, TokensPrompt, token_inputs
+from vllm.inputs import EngineInput, TokensPrompt, tokens_input
@@ -110,12 +110,12 @@ async def _embedding_score(
-        engine_prompts: list[ProcessorInputs] = []
+        engine_inputs: list[EngineInput] = []
-            engine_prompts.append(
diff -- vllm/entrypoints/serve/render/serving.py
@@ -34,9 +34,15 @@
```

- Reviewed files:
  - runtime: `vllm/multimodal/inputs.py` modified +2/-162; `vllm/entrypoints/pooling/score/serving.py` modified +36/-45; `vllm/entrypoints/serve/render/serving.py` modified +38/-37; `vllm/entrypoints/openai/responses/serving.py` modified +22/-26; `vllm/entrypoints/llm.py` modified +22/-22; `vllm/entrypoints/pooling/embed/io_processor.py` modified +20/-20
- Risk and verification: The diff ships test coverage in `tests/entrypoints/openai/chat_completion/test_chat_error.py`, `tests/entrypoints/openai/chat_completion/test_serving_chat.py`, `tests/entrypoints/openai/responses/test_serving_responses.py`, `tests/entrypoints/serve/render/test_launch_render.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38049 - [Model] Add torch.compile support for InternVL vision encoder

- Link: https://github.com/vllm-project/vllm/pull/38049
- Status/date: merged / 2026-03-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/intern_vit.py`; associated commits `38de82231023`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +20/-3, 51 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Add torch.compile support for InternVL vision encoder"; model line: InternVL 3.5; category: model support/runtime entry; main diff: `vllm/model_executor/models/intern_vit.py`; technical summary: Covers "[Model] Add torch.compile support for InternVL vision encoder"; the main implementation surface is `vllm/model_executor/models/intern_vit.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/intern_vit.py` modified +11/-2 (13 lines); hunks: -15,6 +15,10; -280,6 +284,11 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Ten...; symbols: forward, InternVisionEncoderLayer, __init__, touching `forward, InternVisionEncoderLayer, __init__`.
- Code diff details:
  - `vllm/model_executor/models/intern_vit.py` modified +11/-2 (13 lines); hunks: -15,6 +15,10; -280,6 +284,11 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Ten...; symbols: forward, InternVisionEncoderLayer, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/intern_vit.py
@@ -15,6 +15,10 @@
+from vllm.compilation.decorators import (
+    should_torch_compile_mm_encoder,
+    support_torch_compile,
+)
@@ -280,6 +284,11 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+@support_torch_compile(
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/intern_vit.py` modified +11/-2
- Risk and verification: Runtime changes concentrate in `vllm/config/utils.py`, `vllm/model_executor/models/intern_vit.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30566 - Update to transformers v5

- Link: https://github.com/vllm-project/vllm/pull/30566
- Status/date: merged / 2026-04-15
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 41 files, +445/-115, 1409 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Update to transformers v5"; model line: InternVL 3.5; category: docs/tests/CI; main diff: `tests/models/registry.py`, `vllm/model_executor/models/gemma4_mm.py`, `tests/models/multimodal/generation/test_common.py`; technical summary: Covers "Update to transformers v5"; the main implementation surface is `tests/models/registry.py`, `vllm/model_executor/models/gemma4_mm.py`, `tests/models/multimodal/generation/test_common.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/registry.py` modified +130/-9 (139 lines); hunks: -335,7 +335,15 @@ def check_available_online(; -475,6 +483,13 @@ def check_available_online(; symbols: check_available_online, touching `check_available_online`; `vllm/model_executor/models/gemma4_mm.py` modified +36/-15 (51 lines); hunks: -125,8 +125,12 @@ class Gemma4AudioInputs(TensorSchema):; -505,6 +509,8 @@ def _call_hf_processor(; symbols: Gemma4AudioInputs, _call_hf_processor, touching `Gemma4AudioInputs, _call_hf_processor`; `tests/models/multimodal/generation/test_common.py` modified +38/-6 (44 lines); hunks: -186,7 +186,14; -397,14 +404,14; `vllm/tokenizers/registry.py` modified +34/-1 (35 lines); hunks: -1,5 +1,6; -10,6 +11,7; symbols: get_tokenizer, touching `get_tokenizer`.
- Code diff details:
  - `tests/models/registry.py` modified +130/-9 (139 lines); hunks: -335,7 +335,15 @@ def check_available_online(; -475,6 +483,13 @@ def check_available_online(; symbols: check_available_online
  - `vllm/model_executor/models/gemma4_mm.py` modified +36/-15 (51 lines); hunks: -125,8 +125,12 @@ class Gemma4AudioInputs(TensorSchema):; -505,6 +509,8 @@ def _call_hf_processor(; symbols: Gemma4AudioInputs, _call_hf_processor
  - `tests/models/multimodal/generation/test_common.py` modified +38/-6 (44 lines); hunks: -186,7 +186,14; -397,14 +404,14
  - `vllm/tokenizers/registry.py` modified +34/-1 (35 lines); hunks: -1,5 +1,6; -10,6 +11,7; symbols: get_tokenizer
  - `tests/model_executor/test_weight_utils.py` modified +0/-18 (18 lines); hunks: -1,7 +1,6; -10,26 +9,10; symbols: test_hf_transfer_auto_activation, test_download_weights_from_hf, test_missing_target_returns_none
- Key code excerpts:

```diff
diff -- tests/models/registry.py
@@ -335,7 +335,15 @@ def check_available_online(
-        "OpenGVLab/Mono-InternVL-2B", trust_remote_code=True
+        "OpenGVLab/Mono-InternVL-2B",
+        trust_remote_code=True,
+        max_transformers_version="4.57",
+        transformers_version_reason={
+            "vllm": (
diff -- vllm/model_executor/models/gemma4_mm.py
@@ -125,8 +125,12 @@ class Gemma4AudioInputs(TensorSchema):
-    input_features_padded: Annotated[torch.Tensor, TensorShape("bn", "s", "f")]
-    input_features_mask: Annotated[torch.Tensor, TensorShape("bn", "s")]
+    input_features_padded: Annotated[
+        torch.Tensor, TensorShape("bn", "s", "f", dynamic_dims={"s"})
+    ]
+    input_features_mask: Annotated[
diff -- tests/models/multimodal/generation/test_common.py
@@ -186,7 +186,14 @@
```

- Reviewed files:
  - tests: `tests/models/registry.py` modified +130/-9; `tests/models/multimodal/generation/test_common.py` modified +38/-6; `tests/model_executor/test_weight_utils.py` modified +0/-18; `tests/models/multimodal/generation/test_phi4siglip.py` modified +11/-0; `tests/models/utils.py` modified +10/-1
  - runtime: `vllm/model_executor/models/gemma4_mm.py` modified +36/-15; `vllm/tokenizers/registry.py` modified +34/-1; `vllm/model_executor/model_loader/gguf_loader.py` modified +12/-0
- Risk and verification: The diff ships test coverage in `requirements/test/cuda.in`, `requirements/test/cuda.txt`, `requirements/test/nightly-torch.txt`, `requirements/test/rocm.in`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38901 - refactor hard coded device string in test files under tests/compile tests/quantization tests/models and tests/model_executor

- Link: https://github.com/vllm-project/vllm/pull/38901
- Status/date: merged / 2026-04-15
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 24 files, +122/-66, 760 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "refactor hard coded device string in test files under tests/compile tests/quantization tests/models and tests/model_executor"; model line: InternVL 3.5; category: docs/tests/CI; main diff: `tests/models/multimodal/pooling/test_intern_vit.py`, `tests/models/multimodal/pooling/test_radio.py`, `tests/models/test_utils.py`; technical summary: Covers "refactor hard coded device string in test files under tests/compile tests/quantization tests/models and tests/model_executor"; the main implementation surface is `tests/models/multimodal/pooling/test_intern_vit.py`, `tests/models/multimodal/pooling/test_radio.py`, `tests/models/test_utils.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/multimodal/pooling/test_intern_vit.py` modified +8/-4 (12 lines); hunks: -7,6 +7,7; -15,6 +16,8; symbols: run_intern_vit_test, touching `run_intern_vit_test`; `tests/models/multimodal/pooling/test_radio.py` modified +8/-4 (12 lines); hunks: -8,6 +8,7; -17,6 +18,8; symbols: run_radio_test, touching `run_radio_test`; `tests/models/test_utils.py` modified +8/-2 (10 lines); hunks: -10,6 +10,8; -174,8 +176,12 @@ def __exit__(self, exception_type, exception_value, traceba...; symbols: ModuleWithBatchNorm, __init__, __exit__, test_merge_multimodal_embeddings_no_sync, touching `ModuleWithBatchNorm, __init__, __exit__`; `tests/model_executor/test_eagle_quantization.py` modified +3/-2 (5 lines); hunks: -10,9 +10,10.
- Code diff details:
  - `tests/models/multimodal/pooling/test_intern_vit.py` modified +8/-4 (12 lines); hunks: -7,6 +7,7; -15,6 +16,8; symbols: run_intern_vit_test
  - `tests/models/multimodal/pooling/test_radio.py` modified +8/-4 (12 lines); hunks: -8,6 +8,7; -17,6 +18,8; symbols: run_radio_test
  - `tests/models/test_utils.py` modified +8/-2 (10 lines); hunks: -10,6 +10,8; -174,8 +176,12 @@ def __exit__(self, exception_type, exception_value, traceba...; symbols: ModuleWithBatchNorm, __init__, __exit__, test_merge_multimodal_embeddings_no_sync
  - `tests/model_executor/test_eagle_quantization.py` modified +3/-2 (5 lines); hunks: -10,9 +10,10
  - `tests/basic_correctness/test_cumem.py` modified +10/-8 (18 lines); hunks: -13,6 +13,8; -26,13 +28,13 @@ def test_python_error():; symbols: test_python_error, test_basic_cumem
- Key code excerpts:

```diff
diff -- tests/models/multimodal/pooling/test_intern_vit.py
@@ -7,6 +7,7 @@
+from vllm.platforms import current_platform
@@ -15,6 +16,8 @@
+DEVICE_TYPE = current_platform.device_type
@@ -39,9 +42,9 @@ def run_intern_vit_test(
-    ).to("cuda")
+    ).to(DEVICE_TYPE)
diff -- tests/models/multimodal/pooling/test_radio.py
@@ -8,6 +8,7 @@
+from vllm.platforms import current_platform
@@ -17,6 +18,8 @@
+DEVICE_TYPE = current_platform.device_type
@@ -51,7 +54,7 @@ def run_radio_test(
-    ).to("cuda")
+    ).to(DEVICE_TYPE)
diff -- tests/models/test_utils.py
@@ -10,6 +10,8 @@
```

- Reviewed files:
  - tests: `tests/models/multimodal/pooling/test_intern_vit.py` modified +8/-4; `tests/models/multimodal/pooling/test_radio.py` modified +8/-4; `tests/models/test_utils.py` modified +8/-2; `tests/model_executor/test_eagle_quantization.py` modified +3/-2; `tests/basic_correctness/test_cumem.py` modified +10/-8; `tests/quantization/test_torchao.py` modified +9/-8
- Risk and verification: The diff ships test coverage in `tests/basic_correctness/test_cumem.py`, `tests/compile/passes/distributed/test_async_tp.py`, `tests/compile/passes/distributed/test_fusion_all_reduce.py`, `tests/compile/passes/distributed/test_sequence_parallelism.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42347 - [Perf][4/n] Eliminate various GPU CPU syncs

- Link: https://github.com/vllm-project/vllm/pull/42347
- Status/date: merged / 2026-05-19
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 23 files, +129/-108, 606 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Perf][4/n] Eliminate various GPU CPU syncs"; model line: InternVL 3.5; category: performance/backend optimization; main diff: `vllm/model_executor/models/utils.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/granite_speech.py`; technical summary: Covers "[Perf][4/n] Eliminate various GPU CPU syncs"; the main implementation surface is `vllm/model_executor/models/utils.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/model_executor/models/granite_speech.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/utils.py` modified +7/-15 (22 lines); hunks: -30,10 +30,8; -498,10 +496,9 @@ def isin_list(; symbols: isin_list, extract_layer_index, cast_overflow_tensors, fast_topk, touching `isin_list, extract_layer_index, cast_overflow_tensors`; `vllm/model_executor/models/qwen2_5_vl.py` modified +12/-7 (19 lines); hunks: -84,6 +84,7; -679,6 +680,7 @@ def rotary_pos_emb_thw(self, t, h, w):; symbols: rotary_pos_emb_thw, get_rope_by_thw, _get_mm_fields_config, _call_hf_processor, touching `rotary_pos_emb_thw, get_rope_by_thw, _get_mm_fields_config`; `vllm/model_executor/models/granite_speech.py` modified +7/-7 (14 lines); hunks: -143,7 +143,7 @@ def _get_mm_fields_config(; -717,13 +717,13 @@ def _build_input_features_mask(; symbols: _get_mm_fields_config, _get_prompt_updates, _build_input_features_mask, _pad_and_stack_input_features, touching `_get_mm_fields_config, _get_prompt_updates, _build_input_features_mask`; `vllm/model_executor/models/phi4mm_audio.py` modified +9/-3 (12 lines); hunks: -586,7 +586,9 @@ def forward_embeddings(; -605,7 +607,9 @@ def forward_embeddings(; symbols: forward_embeddings, calculate_hs_mask, touching `forward_embeddings, calculate_hs_mask`.
- Code diff details:
  - `vllm/model_executor/models/utils.py` modified +7/-15 (22 lines); hunks: -30,10 +30,8; -498,10 +496,9 @@ def isin_list(; symbols: isin_list, extract_layer_index, cast_overflow_tensors, fast_topk
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +12/-7 (19 lines); hunks: -84,6 +84,7; -679,6 +680,7 @@ def rotary_pos_emb_thw(self, t, h, w):; symbols: rotary_pos_emb_thw, get_rope_by_thw, _get_mm_fields_config, _call_hf_processor
  - `vllm/model_executor/models/granite_speech.py` modified +7/-7 (14 lines); hunks: -143,7 +143,7 @@ def _get_mm_fields_config(; -717,13 +717,13 @@ def _build_input_features_mask(; symbols: _get_mm_fields_config, _get_prompt_updates, _build_input_features_mask, _pad_and_stack_input_features
  - `vllm/model_executor/models/phi4mm_audio.py` modified +9/-3 (12 lines); hunks: -586,7 +586,9 @@ def forward_embeddings(; -605,7 +607,9 @@ def forward_embeddings(; symbols: forward_embeddings, calculate_hs_mask
  - `vllm/model_executor/models/bert.py` modified +3/-6 (9 lines); hunks: -559,13 +559,10 @@ def _encode_token_type_ids(; symbols: _encode_token_type_ids, _decode_token_type_ids
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/utils.py
@@ -30,10 +30,8 @@
-from vllm.utils.platform_utils import (
-    is_pin_memory_available,
-)
+    async_tensor_h2d,
@@ -498,10 +496,9 @@ def isin_list(
-    test_elements = torch.tensor(
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -84,6 +84,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -679,6 +680,7 @@ def rotary_pos_emb_thw(self, t, h, w):
+        pos_ids = pos_ids.to(cos.device, non_blocking=True)
@@ -737,9 +739,10 @@ def get_rope_by_thw(self, t, h, w):
-        cos_thw = cos_thw[window_index_thw, :, :]
+        window_index_thw_dev = window_index_thw.to(cos_thw.device, non_blocking=True)
diff -- vllm/model_executor/models/granite_speech.py
@@ -143,7 +143,7 @@ def _get_mm_fields_config(
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/utils.py` modified +7/-15; `vllm/model_executor/models/qwen2_5_vl.py` modified +12/-7; `vllm/model_executor/models/granite_speech.py` modified +7/-7; `vllm/model_executor/models/phi4mm_audio.py` modified +9/-3; `vllm/model_executor/models/bert.py` modified +3/-6; `vllm/model_executor/models/qwen3_vl.py` modified +6/-3
- Risk and verification: The diff ships test coverage in `tests/v1/logits_processors/test_correctness.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41759 - [MM][Perf][CG] Support ViT full CUDA graph for InternVL

- Link: https://github.com/vllm-project/vllm/pull/41759
- Status/date: merged / 2026-06-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `f25952e59b4a`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +183/-2, 238 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[MM][Perf][CG] Support ViT full CUDA graph for InternVL"; model line: InternVL 3.5; category: performance/backend optimization; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[MM][Perf][CG] Support ViT full CUDA graph for InternVL"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +166/-2 (168 lines); hunks: -10,7 +10,7; -55,6 +55,7; symbols: _get_prompt_updates, InternVLChatModel, get_num_mm_connector_tokens, get_encoder_cudagraph_config, touching `_get_prompt_updates, InternVLChatModel, get_num_mm_connector_tokens`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +166/-2 (168 lines); hunks: -10,7 +10,7; -55,6 +55,7; symbols: _get_prompt_updates, InternVLChatModel, get_num_mm_connector_tokens, get_encoder_cudagraph_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -10,7 +10,7 @@
-from typing import Annotated, Literal, TypeAlias, TypeVar
+from typing import Annotated, Any, Literal, TypeAlias, TypeVar
@@ -55,6 +55,7 @@
+    SupportsEncoderCudaGraph,
@@ -543,7 +544,13 @@ def _get_prompt_updates(
-class InternVLChatModel(nn.Module, SupportsMultiModal, SupportsPP, SupportsLoRA):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +166/-2
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_vit_cudagraph.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45129 - [Model] Remove Mono-InternVL (InternLM2VEForCausalLM)

- Link: https://github.com/vllm-project/vllm/pull/45129
- Status/date: merged / 2026-06-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `f1e13f7df9ad`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +53/-262, 470 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Remove Mono-InternVL (InternLM2VEForCausalLM)"; model line: InternVL 3.5; category: model implementation change; main diff: `vllm/model_executor/models/internvl.py`; technical summary: Covers "[Model] Remove Mono-InternVL (InternLM2VEForCausalLM)"; the main implementation surface is `vllm/model_executor/models/internvl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/internvl.py` modified +12/-39 (51 lines); hunks: -23,7 +23,6; -582,14 +581,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _init_vision_model, _init_mlp1, _parse_and_validate_multimodal_inputs, touching `__init__, _init_vision_model, _init_mlp1`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +12/-39 (51 lines); hunks: -23,7 +23,6; -582,14 +581,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _init_vision_model, _init_mlp1, _parse_and_validate_multimodal_inputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -23,7 +23,6 @@
-    InternVisionPatchModel,
@@ -582,14 +581,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        llm_arch_name = config.text_config.architectures[0]
-        self.is_mono = llm_arch_name == "InternLM2VEForCausalLM"
-                is_mono=self.is_mono,
@@ -604,7 +599,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/internvl.py` modified +12/-39
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_common.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #43586 - [MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR

- Link: https://github.com/vllm-project/vllm/pull/43586
- Status/date: merged / 2026-06-16
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 16 files, +809/-69, 1559 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR"; model line: InternVL 3.5; category: performance/backend optimization; main diff: `vllm/model_executor/models/deepseek_ocr.py`, `docs/design/cuda_graphs_multimodal.md`, `tests/models/multimodal/generation/test_vit_cudagraph.py`; technical summary: Covers "[MM][Perf][CG] Support dual-path ViT full CUDA graph for DeepSeek-OCR"; the main implementation surface is `vllm/model_executor/models/deepseek_ocr.py`, `docs/design/cuda_graphs_multimodal.md`, `tests/models/multimodal/generation/test_vit_cudagraph.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/deepseek_ocr.py` modified +375/-5 (380 lines); hunks: -4,7 +4,7; -15,6 +15,7; symbols: get_replacement_deepseek_vl2, DeepseekOCRForCausalLM, __init__, _encode_local_features, touching `get_replacement_deepseek_vl2, DeepseekOCRForCausalLM, __init__`; `docs/design/cuda_graphs_multimodal.md` modified +63/-16 (79 lines); hunks: -2,6 +2,8; -11,6 +13,8 @@ Vision encoder inference incurs CUDA kernel launch overhead on...; symbols: BudgetGraphMetadata, touching `BudgetGraphMetadata`; `tests/models/multimodal/generation/test_vit_cudagraph.py` modified +41/-15 (56 lines); hunks: -29,6 +29,7 @@ class VitCudagraphTestConfig:; -75,15 +76,16 @@ def step3_vl_chat_template(content: str) -> str:; symbols: VitCudagraphTestConfig, params_with_marks, step3_vl_chat_template, touching `VitCudagraphTestConfig, params_with_marks, step3_vl_chat_template`; `examples/generate/multimodal/vision_language_offline.py` modified +3/-2 (5 lines); hunks: -2533,15 +2533,16 @@ def run_tarsier2(questions: list[str], modality: str) ->...; symbols: run_tarsier2, touching `run_tarsier2`.
- Code diff details:
  - `vllm/model_executor/models/deepseek_ocr.py` modified +375/-5 (380 lines); hunks: -4,7 +4,7; -15,6 +15,7; symbols: get_replacement_deepseek_vl2, DeepseekOCRForCausalLM, __init__, _encode_local_features
  - `docs/design/cuda_graphs_multimodal.md` modified +63/-16 (79 lines); hunks: -2,6 +2,8; -11,6 +13,8 @@ Vision encoder inference incurs CUDA kernel launch overhead on...; symbols: BudgetGraphMetadata
  - `tests/models/multimodal/generation/test_vit_cudagraph.py` modified +41/-15 (56 lines); hunks: -29,6 +29,7 @@ class VitCudagraphTestConfig:; -75,15 +76,16 @@ def step3_vl_chat_template(content: str) -> str:; symbols: VitCudagraphTestConfig, params_with_marks, step3_vl_chat_template
  - `examples/generate/multimodal/vision_language_offline.py` modified +3/-2 (5 lines); hunks: -2533,15 +2533,16 @@ def run_tarsier2(questions: list[str], modality: str) ->...; symbols: run_tarsier2
  - `vllm/model_executor/models/interfaces.py` modified +5/-0 (5 lines); hunks: -1623,6 +1623,7 @@ def postprocess_encoder_output(; -1643,6 +1644,7 @@ def prepare_encoder_cudagraph_capture_inputs(; symbols: postprocess_encoder_output, prepare_encoder_cudagraph_capture_inputs, prepare_encoder_cudagraph_replay_buffers, encoder_cudagraph_forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/deepseek_ocr.py
@@ -4,7 +4,7 @@
-from typing import Annotated, Literal
+from typing import Annotated, Any, Literal
@@ -15,6 +15,7 @@
+    SupportsEncoderCudaGraph,
@@ -52,6 +53,7 @@
+    IMAGE_SIZE,
diff -- docs/design/cuda_graphs_multimodal.md
@@ -2,6 +2,8 @@
+For two-tower vision encoders (e.g., DeepSeek-OCR's SAM + CLIP with dynamic tiling), a **dual-path graph** mode captures two independent sets of CUDA graphs — one for the global i
@@ -11,6 +13,8 @@ Vision encoder inference incurs CUDA kernel launch overhead on the host side. Th
+For two-tower vision encoders such as DeepSeek-OCR (SAM + CLIP with dynamic tiling), the global image path and local patch path have independent token profiles (272 tokens per glo
@@ -37,17 +41,57 @@ class BudgetGraphMetadata:
+When `EncoderCudaGraphConfig.enable_dual_path_graph` is `True`, the manager generates two independent budget lists — `global_token_budgets` (multiples of `global_token_per_image`)
+For dual-path models, the manager routes to `_execute_local_dual_path()`, which constrains both global and local token budgets simultaneously during packing (see [Dual-Path graph
diff -- tests/models/multimodal/generation/test_vit_cudagraph.py
@@ -29,6 +29,7 @@ class VitCudagraphTestConfig:
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/deepseek_ocr.py` modified +375/-5; `vllm/model_executor/models/interfaces.py` modified +5/-0; `vllm/model_executor/models/step3_vl.py` modified +5/-0; `vllm/model_executor/models/glm4_1v.py` modified +4/-0; `vllm/model_executor/models/internvl.py` modified +4/-0
  - docs: `docs/design/cuda_graphs_multimodal.md` modified +63/-16; `examples/generate/multimodal/vision_language_offline.py` modified +3/-2
  - tests: `tests/models/multimodal/generation/test_vit_cudagraph.py` modified +41/-15
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_vit_cudagraph.py`, `tests/v1/cudagraph/test_encoder_cudagraph.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42727 - fix(quantization): Fix AWQ dequantize on Intel XPU and refactor AutoAWQ config

- Link: https://github.com/vllm-project/vllm/pull/42727
- Status/date: merged / 2026-06-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 20 files, +579/-428, 1485 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(quantization): Fix AWQ dequantize on Intel XPU and refactor AutoAWQ config"; model line: InternVL 3.5; category: bug fix; main diff: `vllm/model_executor/layers/quantization/auto_awq.py`, `vllm/model_executor/layers/quantization/awq.py`, `vllm/model_executor/layers/quantization/moe_wna16.py`; technical summary: Covers "fix(quantization): Fix AWQ dequantize on Intel XPU and refactor AutoAWQ config"; the main implementation surface is `vllm/model_executor/layers/quantization/auto_awq.py`, `vllm/model_executor/layers/quantization/awq.py`, `vllm/model_executor/layers/quantization/moe_wna16.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/layers/quantization/auto_awq.py` renamed +285/-71 (356 lines); hunks: -1,14 +1,15; -36,7 +37,6; symbols: _noop_loader, AWQMarlinConfig, for, AutoAWQConfig, touching `_noop_loader, AWQMarlinConfig, for`; `vllm/model_executor/layers/quantization/awq.py` removed +0/-286 (286 lines); hunks: -1,286 +0,0; symbols: AWQConfig, for, __init__, __repr__, touching `AWQConfig, for, __init__`; `vllm/model_executor/layers/quantization/moe_wna16.py` modified +8/-24 (32 lines); hunks: -27,9 +27,6; -55,10 +52,8 @@ def __init__(; symbols: __init__, is_moe_wna16_compatible, get_quant_method, touching `__init__, is_moe_wna16_compatible, get_quant_method`; `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` modified +10/-10 (20 lines); hunks: -728,18 +728,18 @@ def _process_weights_cpu(; -753,7 +753,7 @@ def _process_weights_cpu(; symbols: _process_weights_cpu, convert_to_wna16_moe_kernel_format, touching `_process_weights_cpu, convert_to_wna16_moe_kernel_format`.
- Code diff details:
  - `vllm/model_executor/layers/quantization/auto_awq.py` renamed +285/-71 (356 lines); hunks: -1,14 +1,15; -36,7 +37,6; symbols: _noop_loader, AWQMarlinConfig, for, AutoAWQConfig
  - `vllm/model_executor/layers/quantization/awq.py` removed +0/-286 (286 lines); hunks: -1,286 +0,0; symbols: AWQConfig, for, __init__, __repr__
  - `vllm/model_executor/layers/quantization/moe_wna16.py` modified +8/-24 (32 lines); hunks: -27,9 +27,6; -55,10 +52,8 @@ def __init__(; symbols: __init__, is_moe_wna16_compatible, get_quant_method
  - `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` modified +10/-10 (20 lines); hunks: -728,18 +728,18 @@ def _process_weights_cpu(; -753,7 +753,7 @@ def _process_weights_cpu(; symbols: _process_weights_cpu, convert_to_wna16_moe_kernel_format
  - `vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py` modified +11/-9 (20 lines); hunks: -8,9 +8,8; -125,12 +124,12 @@ def _build_awq_method(self):; symbols: _build_awq_method
- Key code excerpts:

```diff
diff -- vllm/model_executor/layers/quantization/auto_awq.py
@@ -1,14 +1,15 @@
-from typing import TYPE_CHECKING, Any
+from typing import TYPE_CHECKING, Any, Union
+from vllm import _custom_ops as ops
@@ -36,7 +37,6 @@
-from vllm.model_executor.layers.quantization.awq import AWQConfig
@@ -55,7 +55,10 @@
diff -- vllm/model_executor/layers/quantization/awq.py
@@ -1,286 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-from typing import TYPE_CHECKING, Any, Union
-import torch
-from safetensors.torch import _TYPES as _SAFETENSORS_TO_TORCH_DTYPE
-from transformers import PretrainedConfig
diff -- vllm/model_executor/layers/quantization/moe_wna16.py
@@ -27,9 +27,6 @@
```

- Reviewed files:
  - runtime: `vllm/model_executor/layers/quantization/auto_awq.py` renamed +285/-71; `vllm/model_executor/layers/quantization/awq.py` removed +0/-286; `vllm/model_executor/layers/quantization/moe_wna16.py` modified +8/-24; `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` modified +10/-10; `vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py` modified +11/-9; `vllm/model_executor/layers/quantization/__init__.py` modified +5/-4
- Risk and verification: The diff ships test coverage in `tests/quantization/test_auto_awq.py`, `tests/quantization/test_auto_round.py`, `tests/quantization/test_configs.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55779 - [Bugfix][InternVL] Stop the video parser consuming image_embeds

- Link: https://github.com/vllm-project/vllm/pull/55779
- Status/date: merged / 2026-09-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/internvl.py`; associated commits `782f36cd0c79`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/internvl.py` modified +1/-1 (2 lines); hunks: -755,7 +755,7 @@ def _parse_and_validate_video_input(; symbols: _parse_and_validate_video_input, touching `_parse_and_validate_video_input`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +1/-1 (2 lines); hunks: -755,7 +755,7 @@ def _parse_and_validate_video_input(; symbols: _parse_and_validate_video_input
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -755,7 +755,7 @@ def _parse_and_validate_video_input(
-        video_embeds = kwargs.pop("image_embeds", None)
+        video_embeds = kwargs.pop("video_embeds", None)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/internvl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/internvl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68076 - [Bugfix][Multimodal] Don't forward image crop kwargs to the InternVL video processor

- Link: https://github.com/vllm-project/vllm/pull/68076
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_internvl.py`, `vllm/model_executor/models/internvl.py`; associated commits `990372cacb25`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +6/-4, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/internvl.py` modified +3/-3 (6 lines); hunks: -340,9 +340,9 @@ def get_video_processor(self, **kwargs):; symbols: get_video_processor, ctx_video_token, touching `get_video_processor, ctx_video_token`; `tests/models/multimodal/processing/test_internvl.py` modified +3/-1 (4 lines); hunks: -84,7 +84,9 @@ def _run_check(; symbols: _run_check, touching `_run_check`.
- Code diff details:
  - `vllm/model_executor/models/internvl.py` modified +3/-3 (6 lines); hunks: -340,9 +340,9 @@ def get_video_processor(self, **kwargs):; symbols: get_video_processor, ctx_video_token
  - `tests/models/multimodal/processing/test_internvl.py` modified +3/-1 (4 lines); hunks: -84,7 +84,9 @@ def _run_check(; symbols: _run_check
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/internvl.py
@@ -340,9 +340,9 @@ def get_video_processor(self, **kwargs):
-        kwargs.setdefault("image_size", vision_config.image_size)
-        return InternVLChatVideoProcessor(**kwargs)
+        return InternVLChatVideoProcessor(
+            image_size=kwargs.get("image_size", vision_config.image_size)
+        )
diff -- tests/models/multimodal/processing/test_internvl.py
@@ -84,7 +84,9 @@ def _run_check(
-@pytest.mark.parametrize("model_id", ["OpenGVLab/InternVL2-2B"])
+@pytest.mark.parametrize(
+    "model_id", ["OpenGVLab/InternVL2-2B", "OpenGVLab/InternVL3-1B"]
+)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/internvl.py` modified +3/-3
  - tests: `tests/models/multimodal/processing/test_internvl.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_internvl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71335 - [MM] Support mm_device_do_normalize for InternVL

- Link: https://github.com/vllm-project/vllm/pull/71335
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation_ppl_test/test_internvl.py`, `tests/models/multimodal/processing/test_internvl.py`, `vllm/model_executor/models/internvl.py`, `vllm/transformers_utils/processors/internvl.py`; associated commits `b20c89322616`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +150/-8, 305 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation_ppl_test/test_internvl.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: test_ppl, test_ppl_cg, touching `test_ppl, test_ppl_cg`; `tests/models/multimodal/processing/test_internvl.py` modified +44/-0 (44 lines); hunks: -4,6 +4,7; -138,3 +139,46 @@ def test_processor_override(; symbols: test_processor_override, test_mm_device_do_normalize, run, touching `test_processor_override, test_mm_device_do_normalize, run`; `vllm/model_executor/models/internvl.py` modified +28/-3 (31 lines); hunks: -19,6 +19,10; -48,6 +52,8; symbols: get_video_processor, InternVLChatModel, __init__, pixel_shuffle, touching `get_video_processor, InternVLChatModel, __init__`; `vllm/transformers_utils/processors/internvl.py` modified +21/-5 (26 lines); hunks: -30,16 +30,19; -179,10 +182,11 @@ def image_to_pixel_values_internvl(; symbols: build_transform, image_to_pixel_values_internvl, video_to_pixel_values_internvl, __init__, touching `build_transform, image_to_pixel_values_internvl, video_to_pixel_values_internvl`.
- Code diff details:
  - `tests/models/multimodal/generation_ppl_test/test_internvl.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: test_ppl, test_ppl_cg
  - `tests/models/multimodal/processing/test_internvl.py` modified +44/-0 (44 lines); hunks: -4,6 +4,7; -138,3 +139,46 @@ def test_processor_override(; symbols: test_processor_override, test_mm_device_do_normalize, run
  - `vllm/model_executor/models/internvl.py` modified +28/-3 (31 lines); hunks: -19,6 +19,10; -48,6 +52,8; symbols: get_video_processor, InternVLChatModel, __init__, pixel_shuffle
  - `vllm/transformers_utils/processors/internvl.py` modified +21/-5 (26 lines); hunks: -30,16 +30,19; -179,10 +182,11 @@ def image_to_pixel_values_internvl(; symbols: build_transform, image_to_pixel_values_internvl, video_to_pixel_values_internvl, __init__
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation_ppl_test/test_internvl.py
@@ -0,0 +1,54 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from tests.models.utils import GenerateModelInfo
+from .ppl_utils import vqa_ppl_test
+# Qianfan-OCR subclasses InternVLChatModel and uses InternVL's image processor,
diff -- tests/models/multimodal/processing/test_internvl.py
@@ -4,6 +4,7 @@
+import numpy as np
@@ -138,3 +139,46 @@ def test_processor_override(
+@pytest.mark.usefixtures("default_vllm_config")
+@pytest.mark.parametrize("model_id", ["OpenGVLab/InternVL3-1B"])
+def test_mm_device_do_normalize(model_id: str):
+    """Raw pixels normalised on device must match the CPU processor output."""
diff -- vllm/model_executor/models/internvl.py
@@ -19,6 +19,10 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation_ppl_test/test_internvl.py` added +54/-0; `tests/models/multimodal/processing/test_internvl.py` modified +44/-0
  - runtime: `vllm/model_executor/models/internvl.py` modified +28/-3; `vllm/transformers_utils/processors/internvl.py` modified +21/-5
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation_ppl_test/test_internvl.py`, `tests/models/multimodal/processing/test_internvl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72703 - [MM] Support mm_device_do_normalize for the InternVL family

- Link: https://github.com/vllm-project/vllm/pull/72703
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation_ppl_test/test_internvl.py`, `vllm/transformers_utils/processors/internvl.py`; associated commits `f1e010219a6e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +116/-16, 404 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation_ppl_test/test_internvl.py` modified +28/-0 (28 lines); hunks: -10,12 +10,40; `vllm/transformers_utils/processors/internvl.py` modified +21/-4 (25 lines); hunks: -30,16 +30,20; -183,10 +187,17 @@ def image_to_pixel_values_internvl(; symbols: build_transform, image_to_pixel_values_internvl, __init__, touching `build_transform, image_to_pixel_values_internvl, __init__`.
- Code diff details:
  - `tests/models/multimodal/generation_ppl_test/test_internvl.py` modified +28/-0 (28 lines); hunks: -10,12 +10,40
  - `vllm/transformers_utils/processors/internvl.py` modified +21/-4 (25 lines); hunks: -30,16 +30,20; -183,10 +187,17 @@ def image_to_pixel_values_internvl(; symbols: build_transform, image_to_pixel_values_internvl, __init__
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation_ppl_test/test_internvl.py
@@ -10,12 +10,40 @@
+# The other checkpoints need remote code that Transformers cannot load, so their
+# prompts come from the tokenizer, and hf_ppl from the remote-code model on the
+# inputs vLLM processes. <img> and </img> are image layout tokens.
+    GenerateModelInfo(
+        "h2oai/h2ovl-mississippi-800m",
+        trust_remote_code=True,
diff -- vllm/transformers_utils/processors/internvl.py
@@ -30,16 +30,20 @@
-def build_transform(input_size: int, do_normalize: bool = True):
-    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
+def build_transform(
+    input_size: int,
+    do_normalize: bool = True,
+    image_mean: tuple[float, float, float] = IMAGENET_MEAN,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation_ppl_test/test_internvl.py` modified +28/-0
  - runtime: `vllm/transformers_utils/processors/internvl.py` modified +21/-4
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation_ppl_test/test_internvl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
