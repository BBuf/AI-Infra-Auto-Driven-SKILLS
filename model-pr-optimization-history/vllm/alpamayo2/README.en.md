# vLLM Alpamayo 2 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tests/models/multimodal/processing/test_alpamayo2_edge.py` | [#67585](https://github.com/vllm-project/vllm/pull/67585) |
| `tests/models/multimodal/processing/test_alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957) |
| `vllm/model_executor/models/alpamayo2_edge.py` | [#67585](https://github.com/vllm-project/vllm/pull/67585) |
| `vllm/model_executor/models/alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/tokenizers/alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/transformers_utils/configs/alpamayo2_edge.py` | [#67585](https://github.com/vllm-project/vllm/pull/67585) |
| `vllm/transformers_utils/configs/alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |

## PR Coverage Summary

- Git timeline checked through [486a9b171d0e](https://github.com/vllm-project/vllm/commit/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e) on 2026-12-07
- Git-traced PRs: 3
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 3
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-22 | [#62957](https://github.com/vllm-project/vllm/pull/62957) | merged | [Model] Add Alpamayo 2 Super (reasoning model) | `vllm/tokenizers/alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `tests/models/multimodal/processing/test_alpamayo2_super.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/tokenizers/alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py` |
| 2026-12-03 | [#67585](https://github.com/vllm-project/vllm/pull/67585) | merged | [Model] Add Alpamayo 2 Edge (reasoning model) | `vllm/model_executor/models/alpamayo2_edge.py`, `tests/models/multimodal/processing/test_alpamayo2_edge.py`, `vllm/transformers_utils/configs/alpamayo2_edge.py` |

## Per-PR Diff Audit Cards

### PR #62957 - [Model] Add Alpamayo 2 Super (reasoning model)

- Link: https://github.com/vllm-project/vllm/pull/62957
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `vllm/tokenizers/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py`; associated commits `f42421354d47`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +374/-0, 462 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tokenizers/alpamayo2_super.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: Alpamayo2SuperTokenizer, from_pretrained, touching `Alpamayo2SuperTokenizer, from_pretrained`; `vllm/model_executor/models/alpamayo2_super.py` added +98/-0 (98 lines); hunks: -0,0 +1,98; symbols: Alpamayo2SuperProcessingInfo, get_hf_config, get_supported_mm_limits, get_mm_max_tokens_per_item, touching `Alpamayo2SuperProcessingInfo, get_hf_config, get_supported_mm_limits`; `tests/models/multimodal/processing/test_alpamayo2_super.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: processor, test_tokenizer_adds_trajectory_and_special_tokens, test_images_use_the_config_pixel_budget, test_video_input_is_rejected, touching `processor, test_tokenizer_adds_trajectory_and_special_tokens, test_images_use_the_config_pixel_budget`; `vllm/transformers_utils/configs/alpamayo2_super.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: Alpamayo2SuperConfig, __init__, touching `Alpamayo2SuperConfig, __init__`.
- Code diff details:
  - `vllm/tokenizers/alpamayo2_super.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: Alpamayo2SuperTokenizer, from_pretrained
  - `vllm/model_executor/models/alpamayo2_super.py` added +98/-0 (98 lines); hunks: -0,0 +1,98; symbols: Alpamayo2SuperProcessingInfo, get_hf_config, get_supported_mm_limits, get_mm_max_tokens_per_item
  - `tests/models/multimodal/processing/test_alpamayo2_super.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: processor, test_tokenizer_adds_trajectory_and_special_tokens, test_images_use_the_config_pixel_budget, test_video_input_is_rejected
  - `vllm/transformers_utils/configs/alpamayo2_super.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: Alpamayo2SuperConfig, __init__
- Key code excerpts:

```diff
diff -- vllm/tokenizers/alpamayo2_super.py
@@ -0,0 +1,109 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Tokenizer for Alpamayo 2 Super.
+The checkpoint ships the base Qwen3-VL tokenizer. The reference implementation
+(NVlabs/alpamayo2, ``build_alpamayo2_super_tokenizer``) appends the discrete
+trajectory tokens and the model's special tokens in code; the model's
diff -- vllm/model_executor/models/alpamayo2_super.py
@@ -0,0 +1,98 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Alpamayo 2 Super: the Qwen3-VL reasoning model of NVIDIA's driving policy.
+The checkpoint stores a Qwen3-VL model under ``vlm.`` and a flow-matching
+trajectory expert under ``expert.``. vLLM serves the Qwen3-VL part, which
+produces every text output of the model: visual question answering,
diff -- tests/models/multimodal/processing/test_alpamayo2_super.py
@@ -0,0 +1,81 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tokenizers/alpamayo2_super.py` added +109/-0; `vllm/model_executor/models/alpamayo2_super.py` added +98/-0; `vllm/transformers_utils/configs/alpamayo2_super.py` added +62/-0
  - tests: `tests/models/multimodal/processing/test_alpamayo2_super.py` added +81/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_alpamayo2_super.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- Link: https://github.com/vllm-project/vllm/pull/65158
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/alpamayo2_super.py`, `vllm/tokenizers/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py`; associated commits `9b9bd049a736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1847 files, +15690/-15306, 84674 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tokenizers/alpamayo2_super.py` modified +3/-3 (6 lines); hunks: -3,11 +3,11; `vllm/model_executor/models/alpamayo2_super.py` modified +2/-2 (4 lines); hunks: -2,8 +2,8; `vllm/transformers_utils/configs/alpamayo2_super.py` modified +2/-2 (4 lines); hunks: -2,8 +2,8.
- Code diff details:
  - `vllm/tokenizers/alpamayo2_super.py` modified +3/-3 (6 lines); hunks: -3,11 +3,11
  - `vllm/model_executor/models/alpamayo2_super.py` modified +2/-2 (4 lines); hunks: -2,8 +2,8
  - `vllm/transformers_utils/configs/alpamayo2_super.py` modified +2/-2 (4 lines); hunks: -2,8 +2,8
- Key code excerpts:

```diff
diff -- vllm/tokenizers/alpamayo2_super.py
@@ -3,11 +3,11 @@
-(NVlabs/alpamayo2, ``build_alpamayo2_super_tokenizer``) appends the discrete
+(NVlabs/alpamayo2, `build_alpamayo2_super_tokenizer`) appends the discrete
-embeddings and ``traj_ids`` assume those ids. Append them the same way, so
+embeddings and `traj_ids` assume those ids. Append them the same way, so
-special tokens such as ``<|traj_future_start|>`` detokenize.
+special tokens such as `<|traj_future_start|>` detokenize.
diff -- vllm/model_executor/models/alpamayo2_super.py
@@ -2,8 +2,8 @@
-The checkpoint stores a Qwen3-VL model under ``vlm.`` and a flow-matching
-trajectory expert under ``expert.``. vLLM serves the Qwen3-VL part, which
+The checkpoint stores a Qwen3-VL model under `vlm.` and a flow-matching
+trajectory expert under `expert.`. vLLM serves the Qwen3-VL part, which
diff -- vllm/transformers_utils/configs/alpamayo2_super.py
@@ -2,8 +2,8 @@
-The released checkpoint (``model_type: alpamayo2_super``) wraps a Qwen3-VL
-model in ``vlm_config`` and stores a trajectory expert beside it. This shim
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tokenizers/alpamayo2_super.py` modified +3/-3; `vllm/model_executor/models/alpamayo2_super.py` modified +2/-2; `vllm/transformers_utils/configs/alpamayo2_super.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/tokenizers/alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67585 - [Model] Add Alpamayo 2 Edge (reasoning model)

- Link: https://github.com/vllm-project/vllm/pull/67585
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_alpamayo2_edge.py`, `vllm/model_executor/models/alpamayo2_edge.py`, `vllm/transformers_utils/configs/alpamayo2_edge.py`; associated commits `1a3ea0d94d46`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +261/-0, 313 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/alpamayo2_edge.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: Alpamayo2EdgeProcessingInfo, get_hf_config, get_supported_mm_limits, get_mm_max_tokens_per_item, touching `Alpamayo2EdgeProcessingInfo, get_hf_config, get_supported_mm_limits`; `tests/models/multimodal/processing/test_alpamayo2_edge.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: processor, _grid_and_tokens, test_images_use_the_checkpoint_pixel_budget, test_pre_resized_frames_keep_their_size, touching `processor, _grid_and_tokens, test_images_use_the_checkpoint_pixel_budget`; `vllm/transformers_utils/configs/alpamayo2_edge.py` added +53/-0 (53 lines); hunks: -0,0 +1,53; symbols: Alpamayo2EdgeConfig, __init__, touching `Alpamayo2EdgeConfig, __init__`.
- Code diff details:
  - `vllm/model_executor/models/alpamayo2_edge.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: Alpamayo2EdgeProcessingInfo, get_hf_config, get_supported_mm_limits, get_mm_max_tokens_per_item
  - `tests/models/multimodal/processing/test_alpamayo2_edge.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: processor, _grid_and_tokens, test_images_use_the_checkpoint_pixel_budget, test_pre_resized_frames_keep_their_size
  - `vllm/transformers_utils/configs/alpamayo2_edge.py` added +53/-0 (53 lines); hunks: -0,0 +1,53; symbols: Alpamayo2EdgeConfig, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/alpamayo2_edge.py
@@ -0,0 +1,102 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Alpamayo 2 Edge: the Cosmos3-Edge reasoning model of NVIDIA's driving policy.
+The checkpoint stores a Cosmos3-Edge model under `vlm.` and a flow-matching
+trajectory expert under `expert.`. vLLM serves the Cosmos3-Edge part, which
+produces every text output of the model: visual question answering and
diff -- tests/models/multimodal/processing/test_alpamayo2_edge.py
@@ -0,0 +1,85 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from PIL import Image
+from vllm.exceptions import VLLMValidationError
+from vllm.model_executor.models.alpamayo2_edge import (
diff -- vllm/transformers_utils/configs/alpamayo2_edge.py
@@ -0,0 +1,53 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/alpamayo2_edge.py` added +102/-0; `vllm/transformers_utils/configs/alpamayo2_edge.py` added +53/-0
  - tests: `tests/models/multimodal/processing/test_alpamayo2_edge.py` added +85/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_alpamayo2_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
