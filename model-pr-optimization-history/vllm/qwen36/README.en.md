# vLLM Qwen3.6 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/Qwen/Qwen3.6-27B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#63830](https://github.com/vllm-project/vllm/pull/63830), [#65044](https://github.com/vllm-project/vllm/pull/65044), [#67071](https://github.com/vllm-project/vllm/pull/67071), [#68110](https://github.com/vllm-project/vllm/pull/68110), [#68901](https://github.com/vllm-project/vllm/pull/68901) |
| `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#63830](https://github.com/vllm-project/vllm/pull/63830), [#67071](https://github.com/vllm-project/vllm/pull/67071), [#68901](https://github.com/vllm-project/vllm/pull/68901), [#72834](https://github.com/vllm-project/vllm/pull/72834) |
| `tests/evals/gsm8k/configs/Qwen3.6-35B-A3B-NVFP4-MTP-dgx-spark.yaml` | [#68805](https://github.com/vllm-project/vllm/pull/68805) |
| `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml` | [#41652](https://github.com/vllm-project/vllm/pull/41652), [#71856](https://github.com/vllm-project/vllm/pull/71856) |
| `tests/lora/test_qwen36_moe_lora.py` | [#42242](https://github.com/vllm-project/vllm/pull/42242), [#67964](https://github.com/vllm-project/vllm/pull/67964), [#68884](https://github.com/vllm-project/vllm/pull/68884) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 13
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 14
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-05-18 | [#42242](https://github.com/vllm-project/vllm/pull/42242) | merged | [LoRA] Support 2D and 3D MoE LoRA adapter at the same time | `tests/lora/test_qwen36_moe_lora.py`, `vllm/entrypoints/openai/models/serving.py`, `vllm/lora/layers/fused_moe.py` |
| 2026-07-06 | [#41652](https://github.com/vllm-project/vllm/pull/41652) | merged | [Quantization] add humming moe backend to all dense/moe oracles | `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml`, `vllm/model_executor/kernels/linear/scaled_mm/humming.py`, `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` |
| 2026-11-02 | [#65044](https://github.com/vllm-project/vllm/pull/65044) | merged | [Doc] Move the Ascend content of the recipes to vllm-ascend overlays | `recipes/models/Qwen/Qwen3.6-27B.yaml` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-12 | [#67071](https://github.com/vllm-project/vllm/pull/67071) | merged | [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases | `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`, `vllm/entrypoints/llm.py` |
| 2026-11-17 | [#68110](https://github.com/vllm-project/vllm/pull/68110) | merged | [Recipe] Refresh nightly requirements after v0.34.0 | `recipes/models/Qwen/Qwen3.6-27B.yaml` |
| 2026-11-17 | [#67964](https://github.com/vllm-project/vllm/pull/67964) | merged | [CI] Only use trust_remote_code for checkpoints that need it | `tests/lora/test_qwen36_moe_lora.py`, `.buildkite/lm-eval-harness/configs/DeepSeek-V2-Lite-Chat.yaml`, `.buildkite/lm-eval-harness/configs/DeepSeek-V4-Flash-MXFP4.yaml` |
| 2026-11-20 | [#63830](https://github.com/vllm-project/vllm/pull/63830) | merged | [Core][Mamba] Remove mamba_cache_mode | `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`, `vllm/model_executor/models/config.py` |
| 2026-11-23 | [#68884](https://github.com/vllm-project/vllm/pull/68884) | merged | [CI] Use test runner for sampling and LoRA tests | `tests/lora/test_qwen36_moe_lora.py` |
| 2026-11-24 | [#68901](https://github.com/vllm-project/vllm/pull/68901) | merged | [Recipes][XPU] Add validated 8192-token context defaults for some Qwen, Nemotron-3-Nano, and GPT-OSS models on Arc Pro B60/B70 | `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` |
| 2026-12-07 | [#71856](https://github.com/vllm-project/vllm/pull/71856) | merged | [CI] Fix silently skipped Buildkite jobs and right-size mithril-h100-pool steps | `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml`, `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8-rocm.yaml`, `vllm/model_executor/layers/attention/mla_attention.py` |
| 2026-12-09 | [#68805](https://github.com/vllm-project/vllm/pull/68805) | merged | [CI] Add nightly DGX Spark smoke, NVFP4 kernel, GSM8K and MTP steps | `tests/evals/gsm8k/configs/Qwen3.6-35B-A3B-NVFP4-MTP-dgx-spark.yaml` |
| 2026-12-09 | [#72834](https://github.com/vllm-project/vllm/pull/72834) | merged | Enable KV offloading for Qwen3.6-35B-A3B | `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` |

## Per-PR Diff Audit Cards

### PR #42242 - [LoRA] Support 2D and 3D MoE LoRA adapter at the same time

- Link: https://github.com/vllm-project/vllm/pull/42242
- Status/date: merged / 2026-05-18
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/42242 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_qwen36_moe_lora.py`; associated commits `7d5b03378268`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 16 files, +391/-9, 607 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[LoRA] Support 2D and 3D MoE LoRA adapter at the same time"; model line: Qwen3.6; category: performance/backend optimization; main diff: `tests/lora/test_qwen36_moe_lora.py`, `vllm/entrypoints/openai/models/serving.py`, `vllm/lora/layers/fused_moe.py`; technical summary: Covers "[LoRA] Support 2D and 3D MoE LoRA adapter at the same time"; the main implementation surface is `tests/lora/test_qwen36_moe_lora.py`, `vllm/entrypoints/openai/models/serving.py`, `vllm/lora/layers/fused_moe.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/lora/test_qwen36_moe_lora.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: _build_prompts, _generate, _run_mixed_2d_3d_lora_test, test_qwen36_moe_mixed_2d_3d_lora_tp2, touching `_build_prompts, _generate, _run_mixed_2d_3d_lora_test`; `vllm/entrypoints/openai/models/serving.py` modified +4/-1 (5 lines); hunks: -121,7 +121,9 @@ async def init_static_loras(self):; -177,6 +179,7 @@ async def load_lora_adapter(; symbols: init_static_loras, load_lora_adapter, touching `init_static_loras, load_lora_adapter`; `vllm/lora/layers/fused_moe.py` modified +4/-0 (4 lines); hunks: -37,6 +37,10 @@ def __init__(self, base_layer: FusedMoE) -> None:; symbols: __init__, touching `__init__`; `vllm/entrypoints/openai/models/protocol.py` modified +1/-0 (1 lines); hunks: -16,3 +16,4 @@ class LoRAModulePath:; symbols: LoRAModulePath, touching `LoRAModulePath`.
- Code diff details:
  - `tests/lora/test_qwen36_moe_lora.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: _build_prompts, _generate, _run_mixed_2d_3d_lora_test, test_qwen36_moe_mixed_2d_3d_lora_tp2
  - `vllm/entrypoints/openai/models/serving.py` modified +4/-1 (5 lines); hunks: -121,7 +121,9 @@ async def init_static_loras(self):; -177,6 +179,7 @@ async def load_lora_adapter(; symbols: init_static_loras, load_lora_adapter
  - `vllm/lora/layers/fused_moe.py` modified +4/-0 (4 lines); hunks: -37,6 +37,10 @@ def __init__(self, base_layer: FusedMoE) -> None:; symbols: __init__
  - `vllm/entrypoints/openai/models/protocol.py` modified +1/-0 (1 lines); hunks: -16,3 +16,4 @@ class LoRAModulePath:; symbols: LoRAModulePath
  - `vllm/entrypoints/serve/lora/api_router.py` modified +1/-0 (1 lines); hunks: -37,6 +37,7 @@ def attach_router(app: FastAPI):; symbols: attach_router
- Key code excerpts:

```diff
diff -- tests/lora/test_qwen36_moe_lora.py
@@ -0,0 +1,156 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+import vllm
+import vllm.config
+from vllm.assets.image import ImageAsset
diff -- vllm/entrypoints/openai/models/serving.py
@@ -121,7 +121,9 @@ async def init_static_loras(self):
-                lora_path=lora.path, lora_name=lora.name
+                lora_path=lora.path,
+                lora_name=lora.name,
+                is_3d_lora_weight=lora.is_3d_lora_weight,
@@ -177,6 +179,7 @@ async def load_lora_adapter(
+                is_3d_lora_weight=request.is_3d_lora_weight,
diff -- vllm/lora/layers/fused_moe.py
@@ -37,6 +37,10 @@ def __init__(self, base_layer: FusedMoE) -> None:
```

- Reviewed files:
  - tests: `tests/lora/test_qwen36_moe_lora.py` added +156/-0
  - runtime: `vllm/entrypoints/openai/models/serving.py` modified +4/-1; `vllm/lora/layers/fused_moe.py` modified +4/-0; `vllm/entrypoints/openai/models/protocol.py` modified +1/-0; `vllm/entrypoints/serve/lora/api_router.py` modified +1/-0; `vllm/entrypoints/serve/lora/protocol.py` modified +1/-0; `vllm/lora/model_manager.py` modified +117/-3
- Risk and verification: The diff ships test coverage in `tests/lora/conftest.py`, `tests/lora/test_qwen36_moe_lora.py`, `tests/lora/test_qwen3moe_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41652 - [Quantization] add humming moe backend to all dense/moe oracles

- Link: https://github.com/vllm-project/vllm/pull/41652
- Status/date: merged / 2026-07-06
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/41652 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml`; associated commits `d891b9bd51ce`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 73 files, +1336/-122, 2552 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Quantization] add humming moe backend to all dense/moe oracles"; model line: Qwen3.6; category: performance/backend optimization; main diff: `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml`, `vllm/model_executor/kernels/linear/scaled_mm/humming.py`, `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py`; technical summary: Covers "[Quantization] add humming moe backend to all dense/moe oracles"; the main implementation surface is `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml`, `vllm/model_executor/kernels/linear/scaled_mm/humming.py`, `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml` added +10/-0 (10 lines); hunks: -0,0 +1,10; `vllm/model_executor/kernels/linear/scaled_mm/humming.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: HummingFP8ScaledMMLinearKernel, is_supported, can_implement, process_weights_after_loading, touching `HummingFP8ScaledMMLinearKernel, is_supported, can_implement`; `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` modified +111/-21 (132 lines); hunks: -11,6 +11,7; -46,6 +47,7; symbols: WNA16MoEBackend, backend_to_kernel_cls, for, _get_priority_backends, touching `WNA16MoEBackend, backend_to_kernel_cls, for`; `vllm/model_executor/layers/fused_moe/oracle/int8.py` modified +82/-1 (83 lines); hunks: -2,6 +2,7; -22,13 +23,15; symbols: Int8MoeBackend, _get_priority_backends, backend_to_kernel_cls, map_int8_backend, touching `Int8MoeBackend, _get_priority_backends, backend_to_kernel_cls`.
- Code diff details:
  - `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml` added +10/-0 (10 lines); hunks: -0,0 +1,10
  - `vllm/model_executor/kernels/linear/scaled_mm/humming.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: HummingFP8ScaledMMLinearKernel, is_supported, can_implement, process_weights_after_loading
  - `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` modified +111/-21 (132 lines); hunks: -11,6 +11,7; -46,6 +47,7; symbols: WNA16MoEBackend, backend_to_kernel_cls, for, _get_priority_backends
  - `vllm/model_executor/layers/fused_moe/oracle/int8.py` modified +82/-1 (83 lines); hunks: -2,6 +2,7; -22,13 +23,15; symbols: Int8MoeBackend, _get_priority_backends, backend_to_kernel_cls, map_int8_backend
  - `vllm/model_executor/layers/fused_moe/oracle/fp8.py` modified +81/-0 (81 lines); hunks: -1,6 +1,7; -45,6 +46,7 @@ class Fp8MoeBackend(Enum):; symbols: Fp8MoeBackend, _get_priority_backends, backend_to_kernel_cls, map_fp8_backend
- Key code excerpts:

```diff
diff -- tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml
@@ -0,0 +1,10 @@
+model_name: "RedHatAI/Qwen3.6-35B-A3B-NVFP4"
+accuracy_threshold: 0.91
+num_questions: 1319
+num_fewshot: 5
+gen_prefix: " <think>\n\n</think>\n"
+server_args: >-
diff -- vllm/model_executor/kernels/linear/scaled_mm/humming.py
@@ -0,0 +1,156 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import torch
+from vllm.logger import init_logger
+from vllm.model_executor.layers.quantization.utils.humming_utils import (
+    convert_linear_layer_to_humming_standard,
diff -- vllm/model_executor/layers/fused_moe/oracle/int_wna16.py
@@ -11,6 +11,7 @@
```

- Reviewed files:
  - tests: `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml` added +10/-0
  - runtime: `vllm/model_executor/kernels/linear/scaled_mm/humming.py` added +156/-0; `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` modified +111/-21; `vllm/model_executor/layers/fused_moe/oracle/int8.py` modified +82/-1; `vllm/model_executor/layers/fused_moe/oracle/fp8.py` modified +81/-0; `vllm/model_executor/kernels/linear/nvfp4/humming.py` added +73/-0; `vllm/model_executor/layers/fused_moe/oracle/nvfp4.py` modified +69/-1
- Risk and verification: The diff ships test coverage in `tests/evals/gsm8k/configs/humming/Qwen2-1.5B-Instruct-FP8W8-humming-act-fp8.yaml`, `tests/evals/gsm8k/configs/humming/Qwen2-1.5B-Instruct-FP8W8-humming.yaml`, `tests/evals/gsm8k/configs/humming/Qwen3-0.6B-MXFP8-humming-act-fp8.yaml`, `tests/evals/gsm8k/configs/humming/Qwen3-0.6B-MXFP8-humming.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Qwen/Qwen3.6-27B.yaml` added +637/-0 (637 lines); hunks: -0,0 +1,637; `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` added +381/-0 (381 lines); hunks: -0,0 +1,381.
- Code diff details:
  - `recipes/models/Qwen/Qwen3.6-27B.yaml` added +637/-0 (637 lines); hunks: -0,0 +1,637
  - `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` added +381/-0 (381 lines); hunks: -0,0 +1,381
- Key code excerpts:

```diff
diff -- recipes/models/Qwen/Qwen3.6-27B.yaml
@@ -0,0 +1,637 @@
+meta:
+  title: "Qwen3.6-27B"
+  slug: "Qwen3.6-27b"
+  provider: "Qwen"
+  description: "Qwen3.6 dense multimodal model (27B) with gated delta networks hybrid attention, MTP, and 262K context"
+  date_added: 2026-04-22
diff -- recipes/models/Qwen/Qwen3.6-35B-A3B.yaml
@@ -0,0 +1,381 @@
+meta:
+  title: "Qwen3.6-35B-A3B"
+  slug: "qwen3.6-35b-a3b"
+  provider: "Qwen"
+  description: "Smaller Qwen3.6 multimodal MoE model (35B total / 3B active) with BF16, FP8, and NVIDIA NVFP4 variants"
+  date_added: 2026-04-16
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Qwen/Qwen3.6-27B.yaml` added +637/-0; `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` added +381/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #65044 - [Doc] Move the Ascend content of the recipes to vllm-ascend overlays

- Link: https://github.com/vllm-project/vllm/pull/65044
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3.6-27B.yaml`; associated commits `7fc467825d43`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 11 files, +10/-814, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +0/-114 (114 lines).
- Code diff details:
  - `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +0/-114 (114 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +0/-114
- Risk and verification: The matched documentation or recipe is in `recipes/models/Qwen/Qwen3.6-27B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`, `tests/evals/gsm8k/configs/humming/Qwen3.6-35B-A3B-NVFP4-humming.yaml`, `tests/lora/test_qwen36_moe_lora.py`; associated commits `1bd28e713bb9`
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

### PR #67071 - [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases

- Link: https://github.com/vllm-project/vllm/pull/67071
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`; associated commits `3b95523ed904`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 153 files, +199/-462, 2952 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +0/-8 (8 lines); hunks: -136,8 +136,6 @@ variants:; -173,8 +171,6 @@ variants:; `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +0/-6 (6 lines); hunks: -156,8 +156,6 @@ variants:; -181,8 +179,6 @@ variants:; `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM, touching `LLM`; `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization, touching `CacheConfig, device_memory_utilization`.
- Code diff details:
  - `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +0/-8 (8 lines); hunks: -136,8 +136,6 @@ variants:; -173,8 +171,6 @@ variants:
  - `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +0/-6 (6 lines); hunks: -156,8 +156,6 @@ variants:; -181,8 +179,6 @@ variants:
  - `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM
  - `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization
  - `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len
- Key code excerpts:

```diff
diff -- recipes/models/Qwen/Qwen3.6-27B.yaml
@@ -136,8 +136,6 @@ variants:
-          - "--gpu-memory-utilization"
-          - "0.92"
@@ -173,8 +171,6 @@ variants:
-          - "--gpu-memory-utilization"
-          - "0.9"
@@ -194,8 +190,6 @@ variants:
diff -- recipes/models/Qwen/Qwen3.6-35B-A3B.yaml
@@ -156,8 +156,6 @@ variants:
-          - "--gpu-memory-utilization"
-          - "0.92"
@@ -181,8 +179,6 @@ variants:
-          - "--gpu-memory-utilization"
-          - "0.9"
@@ -209,8 +205,6 @@ variants:
diff -- vllm/entrypoints/llm.py
@@ -110,6 +110,10 @@ class LLM(
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +0/-8; `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +0/-6
  - runtime: `vllm/entrypoints/llm.py` modified +4/-0; `vllm/config/cache.py` modified +8/-1; `vllm/v1/core/kv_cache_planning.py` modified +7/-2; `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/entrypoints/llm.py`, `vllm/config/cache.py`, `vllm/v1/core/kv_cache_planning.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68110 - [Recipe] Refresh nightly requirements after v0.34.0

- Link: https://github.com/vllm-project/vllm/pull/68110
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3.6-27B.yaml`; associated commits `96b0d1466d6b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 22 files, +102/-168, 851 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +3/-4 (7 lines); hunks: -4,7 +4,7 @@ meta:; -127,7 +127,6 @@ variants:.
- Code diff details:
  - `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +3/-4 (7 lines); hunks: -4,7 +4,7 @@ meta:; -127,7 +127,6 @@ variants:
- Key code excerpts:

```diff
diff -- recipes/models/Qwen/Qwen3.6-27B.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-10-12
+  date_updated: 2026-11-17
@@ -127,7 +127,6 @@ variants:
-    nightly_required: true
@@ -246,7 +245,7 @@ guide: |
-  - **NVFP4 vLLM version:** >= 0.28.0 (currently nightly). 0.24.0 loads the
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +3/-4
- Risk and verification: The matched documentation or recipe is in `recipes/models/Qwen/Qwen3.6-27B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #67964 - [CI] Only use trust_remote_code for checkpoints that need it

- Link: https://github.com/vllm-project/vllm/pull/67964
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_qwen36_moe_lora.py`; associated commits `891a2d787efb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 168 files, +225/-497, 2980 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_qwen36_moe_lora.py` modified +0/-1 (1 lines); hunks: -68,7 +68,6 @@ def _run_mixed_2d_3d_lora_test(; symbols: _run_mixed_2d_3d_lora_test, touching `_run_mixed_2d_3d_lora_test`; `.buildkite/lm-eval-harness/configs/DeepSeek-V2-Lite-Chat.yaml` modified +0/-1 (1 lines); hunks: -10,4 +10,3 @@ tasks:; `.buildkite/lm-eval-harness/configs/DeepSeek-V4-Flash-MXFP4.yaml` modified +0/-1 (1 lines); hunks: -16,7 +16,6 @@ max_model_len: 8192; `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml` modified +0/-1 (1 lines); hunks: -12,4 +12,3 @@ max_model_len: 262144.
- Code diff details:
  - `tests/lora/test_qwen36_moe_lora.py` modified +0/-1 (1 lines); hunks: -68,7 +68,6 @@ def _run_mixed_2d_3d_lora_test(; symbols: _run_mixed_2d_3d_lora_test
  - `.buildkite/lm-eval-harness/configs/DeepSeek-V2-Lite-Chat.yaml` modified +0/-1 (1 lines); hunks: -10,4 +10,3 @@ tasks:
  - `.buildkite/lm-eval-harness/configs/DeepSeek-V4-Flash-MXFP4.yaml` modified +0/-1 (1 lines); hunks: -16,7 +16,6 @@ max_model_len: 8192
  - `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml` modified +0/-1 (1 lines); hunks: -12,4 +12,3 @@ max_model_len: 262144
  - `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8-xpu.yaml` modified +0/-1 (1 lines); hunks: -13,4 +13,3 @@ kv_cache_dtype: fp8
- Key code excerpts:

```diff
diff -- tests/lora/test_qwen36_moe_lora.py
@@ -68,7 +68,6 @@ def _run_mixed_2d_3d_lora_test(
-        trust_remote_code=True,
diff -- .buildkite/lm-eval-harness/configs/DeepSeek-V2-Lite-Chat.yaml
@@ -10,4 +10,3 @@ tasks:
-trust_remote_code: True
diff -- .buildkite/lm-eval-harness/configs/DeepSeek-V4-Flash-MXFP4.yaml
@@ -16,7 +16,6 @@ max_model_len: 8192
-trust_remote_code: true
diff -- .buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml
@@ -12,4 +12,3 @@ max_model_len: 262144
-trust_remote_code: true
diff -- .buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8-xpu.yaml
@@ -13,4 +13,3 @@ kv_cache_dtype: fp8
-trust_remote_code: true
diff -- .buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8.yaml
@@ -14,4 +14,3 @@ kv_cache_dtype: fp8
-trust_remote_code: true
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_qwen36_moe_lora.py` modified +0/-1
  - runtime: `.buildkite/lm-eval-harness/configs/DeepSeek-V2-Lite-Chat.yaml` modified +0/-1; `.buildkite/lm-eval-harness/configs/DeepSeek-V4-Flash-MXFP4.yaml` modified +0/-1; `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml` modified +0/-1; `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8-xpu.yaml` modified +0/-1; `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8.yaml` modified +0/-1
- Risk and verification: The selected diff files include tests in `tests/lora/test_qwen36_moe_lora.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63830 - [Core][Mamba] Remove mamba_cache_mode

- Link: https://github.com/vllm-project/vllm/pull/63830
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`; associated commits `9a4930a79784`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 116 files, +535/-555, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +1/-1 (2 lines); `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +1/-1 (2 lines); `vllm/model_executor/models/config.py` modified +2/-16 (18 lines); `vllm/model_executor/warmup/replayssm_warmup.py` modified +10/-5 (15 lines).
- Code diff details:
  - `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +1/-1 (2 lines)
  - `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +1/-1 (2 lines)
  - `vllm/model_executor/models/config.py` modified +2/-16 (18 lines)
  - `vllm/model_executor/warmup/replayssm_warmup.py` modified +10/-5 (15 lines)
  - `vllm/model_executor/layers/attention/attention.py` modified +9/-0 (9 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +1/-1; `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +1/-1
  - runtime: `vllm/model_executor/models/config.py` modified +2/-16; `vllm/model_executor/warmup/replayssm_warmup.py` modified +10/-5; `vllm/model_executor/layers/attention/attention.py` modified +9/-0; `vllm/model_executor/layers/attention/mla_attention.py` modified +7/-0; `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` modified +3/-3; `vllm/models/kimi_k3/nvidia/kda_metadata.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/config.py`, `vllm/model_executor/warmup/replayssm_warmup.py`, `vllm/model_executor/layers/attention/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68884 - [CI] Use test runner for sampling and LoRA tests

- Link: https://github.com/vllm-project/vllm/pull/68884
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/lora/test_qwen36_moe_lora.py`; associated commits `ee1d07c7b2c3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +861/-801, 2584 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/lora/test_qwen36_moe_lora.py` modified +54/-49 (103 lines); hunks: -51,13 +51,14 @@ def _generate(llm: vllm.LLM, lora_request) -> list[str]:; -74,64 +75,66 @@ def _run_mixed_2d_3d_lora_test(; symbols: _generate, _run_mixed_2d_3d_lora_test, test_qwen36_moe_mixed_2d_3d_lora_tp2, touching `_generate, _run_mixed_2d_3d_lora_test, test_qwen36_moe_mixed_2d_3d_lora_tp2`.
- Code diff details:
  - `tests/lora/test_qwen36_moe_lora.py` modified +54/-49 (103 lines); hunks: -51,13 +51,14 @@ def _generate(llm: vllm.LLM, lora_request) -> list[str]:; -74,64 +75,66 @@ def _run_mixed_2d_3d_lora_test(; symbols: _generate, _run_mixed_2d_3d_lora_test, test_qwen36_moe_mixed_2d_3d_lora_tp2
- Key code excerpts:

```diff
diff -- tests/lora/test_qwen36_moe_lora.py
@@ -51,13 +51,14 @@ def _generate(llm: vllm.LLM, lora_request) -> list[str]:
+    vllm_runner,
-    llm = vllm.LLM(
-        model=MODEL_PATH,
+    with vllm_runner(
+        MODEL_PATH,
@@ -74,64 +75,66 @@ def _run_mixed_2d_3d_lora_test(
```

- Extracted files (not manually reviewed):
  - tests: `tests/lora/test_qwen36_moe_lora.py` modified +54/-49
- Risk and verification: The selected diff files include tests in `tests/lora/test_qwen36_moe_lora.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68901 - [Recipes][XPU] Add validated 8192-token context defaults for some Qwen, Nemotron-3-Nano, and GPT-OSS models on Arc Pro B60/B70

- Link: https://github.com/vllm-project/vllm/pull/68901
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`; associated commits `03a905b941a2`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 10 files, +115/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +8/-0 (8 lines); `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +8/-0 (8 lines).
- Code diff details:
  - `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +8/-0 (8 lines)
  - `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +8/-0 (8 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Qwen/Qwen3.6-27B.yaml` modified +8/-0; `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +8/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/Qwen/Qwen3.6-27B.yaml`, `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #71856 - [CI] Fix silently skipped Buildkite jobs and right-size mithril-h100-pool steps

- Status/date: merged / 2026-12-07T20:47:58Z

The Buildkite change restores jobs missed by path filters and moves selected evaluations to appropriately sized H100 workers. Model entries in the CI matrix are evaluation inputs, including explicit few-shot and length settings. Check the job-selection rules and actual job result before using this revision as accuracy evidence.

`num_fewshot: 5` · [Changed source: `.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8-rocm.yaml`](https://github.com/vllm-project/vllm/blob/ad1d7b40531aad1947864300a96edcfa13918985/.buildkite/lm-eval-harness/configs/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8-rocm.yaml) · [Full patch, 2,472 lines, 59 files, +1034/−176](https://github.com/vllm-project/vllm/pull/71856/files)

### PR #68805 - [CI] Add nightly DGX Spark smoke, NVFP4 kernel, GSM8K and MTP steps

- Link: https://github.com/vllm-project/vllm/pull/68805
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/Qwen3.6-35B-A3B-NVFP4-MTP-dgx-spark.yaml`; associated commits `4145bc3e2051`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +169/-2, 220 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/evals/gsm8k/configs/Qwen3.6-35B-A3B-NVFP4-MTP-dgx-spark.yaml` added +21/-0 (21 lines); hunks: -0,0 +1,21.
- Code diff details:
  - `tests/evals/gsm8k/configs/Qwen3.6-35B-A3B-NVFP4-MTP-dgx-spark.yaml` added +21/-0 (21 lines); hunks: -0,0 +1,21
- Key code excerpts:

```diff
diff -- tests/evals/gsm8k/configs/Qwen3.6-35B-A3B-NVFP4-MTP-dgx-spark.yaml
@@ -0,0 +1,21 @@
+# Kernel flags and the 3-token MTP draft follow the dgx_spark_gb10 override of
+# the nvfp4 variant in recipes/models/Qwen/Qwen3.6-35B-A3B.yaml. The mtp.*
+# layers are BF16 (quantization_config.ignore), so the draft MoE is pinned to
+# Triton; --moe-backend marlin only applies to the NVFP4 target.
+model_name: "nvidia/Qwen3.6-35B-A3B-NVFP4"
+accuracy_threshold: 0.918
```

- Extracted files (not manually reviewed):
  - tests: `tests/evals/gsm8k/configs/Qwen3.6-35B-A3B-NVFP4-MTP-dgx-spark.yaml` added +21/-0
- Risk and verification: The selected diff files include tests in `tests/evals/gsm8k/configs/Qwen3.6-35B-A3B-NVFP4-MTP-dgx-spark.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72834 - Enable KV offloading for Qwen3.6-35B-A3B

- Link: https://github.com/vllm-project/vllm/pull/72834
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`; associated commits `e49b97a31895`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +47/-1, 69 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +47/-1 (48 lines); hunks: -4,7 +4,7 @@ meta:; -256,6 +256,10 @@ variants:.
- Code diff details:
  - `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +47/-1 (48 lines); hunks: -4,7 +4,7 @@ meta:; -256,6 +256,10 @@ variants:
- Key code excerpts:

```diff
diff -- recipes/models/Qwen/Qwen3.6-35B-A3B.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-09-14
+  date_updated: 2026-12-08
@@ -256,6 +256,10 @@ variants:
+kv_offload_support:
+  offloading_cpu: verified
+  offloading_fs: verified
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml` modified +47/-1
- Risk and verification: The matched documentation or recipe is in `recipes/models/Qwen/Qwen3.6-35B-A3B.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
