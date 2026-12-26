# vLLM Alpamayo 2 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tests/models/multimodal/processing/test_alpamayo2_edge.py` | [#67585](https://github.com/vllm-project/vllm/pull/67585) |
| `tests/models/multimodal/processing/test_alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957) |
| `vllm/model_executor/models/alpamayo2_edge.py` | [#67585](https://github.com/vllm-project/vllm/pull/67585), [#73561](https://github.com/vllm-project/vllm/pull/73561) |
| `vllm/model_executor/models/alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/tokenizers/alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/transformers_utils/configs/alpamayo2_edge.py` | [#67585](https://github.com/vllm-project/vllm/pull/67585) |
| `vllm/transformers_utils/configs/alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 4
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 5
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-22 | [#62957](https://github.com/vllm-project/vllm/pull/62957) | merged | [Model] Add Alpamayo 2 Super (reasoning model) | `vllm/tokenizers/alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `tests/models/multimodal/processing/test_alpamayo2_super.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/tokenizers/alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-12-03 | [#67585](https://github.com/vllm-project/vllm/pull/67585) | merged | [Model] Add Alpamayo 2 Edge (reasoning model) | `vllm/model_executor/models/alpamayo2_edge.py`, `tests/models/multimodal/processing/test_alpamayo2_edge.py`, `vllm/transformers_utils/configs/alpamayo2_edge.py` |
| 2026-12-11 | [#73561](https://github.com/vllm-project/vllm/pull/73561) | merged | [MM] Support mm_device_do_normalize for Cosmos3-Edge | `vllm/model_executor/models/alpamayo2_edge.py` |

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

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `vllm/tokenizers/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py`; associated commits `1bd28e713bb9`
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

### PR #73561 - [MM] Support mm_device_do_normalize for Cosmos3-Edge

- Link: https://github.com/vllm-project/vllm/pull/73561
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/alpamayo2_edge.py`; associated commits `e0a4fb81bee6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +59/-3, 136 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/alpamayo2_edge.py` modified +3/-0 (3 lines); hunks: -54,6 +54,9 @@ def get_supported_mm_processor_kwargs(self) -> dict[str, set[s...; symbols: get_supported_mm_processor_kwargs, Alpamayo2EdgeForConditionalGeneration, touching `get_supported_mm_processor_kwargs, Alpamayo2EdgeForConditionalGeneration`.
- Code diff details:
  - `vllm/model_executor/models/alpamayo2_edge.py` modified +3/-0 (3 lines); hunks: -54,6 +54,9 @@ def get_supported_mm_processor_kwargs(self) -> dict[str, set[s...; symbols: get_supported_mm_processor_kwargs, Alpamayo2EdgeForConditionalGeneration
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/alpamayo2_edge.py
@@ -54,6 +54,9 @@ def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
+    # Not validated for Alpamayo2-Edge; keep CPU-side normalization.
+    supports_mm_device_do_normalize = False
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/alpamayo2_edge.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/alpamayo2_edge.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
