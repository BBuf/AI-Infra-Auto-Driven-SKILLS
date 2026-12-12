# TensorRT-LLM Muse Spark Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` | [#22166](https://github.com/NVIDIA/TensorRT-LLM/pull/22166), [#22498](https://github.com/NVIDIA/TensorRT-LLM/pull/22498), [#23239](https://github.com/NVIDIA/TensorRT-LLM/pull/23239), [#23278](https://github.com/NVIDIA/TensorRT-LLM/pull/23278), [#23544](https://github.com/NVIDIA/TensorRT-LLM/pull/23544) |
| `docs/source/deployment-guide/deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md` | [#22166](https://github.com/NVIDIA/TensorRT-LLM/pull/22166) |
| `examples/configs/curated/musespark-open-agentic-balanced.yaml` | [#22498](https://github.com/NVIDIA/TensorRT-LLM/pull/22498) |
| `examples/configs/curated/musespark-open-agentic-max-throughput.yaml` | [#22498](https://github.com/NVIDIA/TensorRT-LLM/pull/22498) |
| `examples/configs/curated/musespark-open.yaml` | [#22166](https://github.com/NVIDIA/TensorRT-LLM/pull/22166), [#22498](https://github.com/NVIDIA/TensorRT-LLM/pull/22498) |
| `examples/musespark_open/README.md` | [#22166](https://github.com/NVIDIA/TensorRT-LLM/pull/22166), [#22498](https://github.com/NVIDIA/TensorRT-LLM/pull/22498) |
| `examples/musespark_open/spec_dflash.yaml` | [#22166](https://github.com/NVIDIA/TensorRT-LLM/pull/22166), [#23544](https://github.com/NVIDIA/TensorRT-LLM/pull/23544) |
| `tensorrt_llm/_torch/configs/musespark_open.py` | [#20643](https://github.com/NVIDIA/TensorRT-LLM/pull/20643) |
| `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_format.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_weight_mapper.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tensorrt_llm/_torch/models/modeling_musespark_open.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356), [#21778](https://github.com/NVIDIA/TensorRT-LLM/pull/21778) |
| `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` | [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802), [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334), [#23544](https://github.com/NVIDIA/TensorRT-LLM/pull/23544) |
| `tensorrt_llm/_torch/models/musespark_open_audio.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tensorrt_llm/_torch/models/musespark_open_boundary.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tensorrt_llm/_torch/models/musespark_open_kernels.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tensorrt_llm/_torch/models/musespark_open_vision.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#23544](https://github.com/NVIDIA/TensorRT-LLM/pull/23544) |
| `tensorrt_llm/_torch/models/musespark_open_vision_processing.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tensorrt_llm/llmapi/reasoning/musespark.py` | [#21049](https://github.com/NVIDIA/TensorRT-LLM/pull/21049) |
| `tensorrt_llm/serve/extensions/musespark.py` | [#21049](https://github.com/NVIDIA/TensorRT-LLM/pull/21049), [#22954](https://github.com/NVIDIA/TensorRT-LLM/pull/22954) |
| `tensorrt_llm/serve/tool_parser/musespark_parser.py` | [#21049](https://github.com/NVIDIA/TensorRT-LLM/pull/21049), [#22711](https://github.com/NVIDIA/TensorRT-LLM/pull/22711) |
| `tests/integration/defs/accuracy/test_musespark_open.py` | [#22167](https://github.com/NVIDIA/TensorRT-LLM/pull/22167), [#23239](https://github.com/NVIDIA/TensorRT-LLM/pull/23239) |
| `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml` | [#23635](https://github.com/NVIDIA/TensorRT-LLM/pull/23635) |
| `tests/unittest/_torch/modeling/test_modeling_musespark_open.py` | [#20711](https://github.com/NVIDIA/TensorRT-LLM/pull/20711), [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#22167](https://github.com/NVIDIA/TensorRT-LLM/pull/22167) |
| `tests/unittest/_torch/modeling/test_modeling_musespark_open_vision.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#23544](https://github.com/NVIDIA/TensorRT-LLM/pull/23544) |
| `tests/unittest/_torch/modeling/test_musespark_open_allreduce_strategy.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tests/unittest/_torch/modeling/test_musespark_open_boundary_fusion.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_cluster_boundary.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_config.py` | [#20643](https://github.com/NVIDIA/TensorRT-LLM/pull/20643) |
| `tests/unittest/_torch/modeling/test_musespark_open_finalize_allreduce.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_finalize_dispatch.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356), [#22226](https://github.com/NVIDIA/TensorRT-LLM/pull/22226) |
| `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356), [#22055](https://github.com/NVIDIA/TensorRT-LLM/pull/22055) |
| `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356), [#22226](https://github.com/NVIDIA/TensorRT-LLM/pull/22226) |
| `tests/unittest/_torch/modeling/test_musespark_open_format.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356), [#22226](https://github.com/NVIDIA/TensorRT-LLM/pull/22226) |
| `tests/unittest/_torch/modeling/test_musespark_open_fusion_switches.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#21778](https://github.com/NVIDIA/TensorRT-LLM/pull/21778) |
| `tests/unittest/_torch/modeling/test_musespark_open_moe_prepare_overlap.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#22167](https://github.com/NVIDIA/TensorRT-LLM/pull/22167) |
| `tests/unittest/_torch/modeling/test_musespark_open_norm_gate.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_nvtx_ranges.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#22167](https://github.com/NVIDIA/TensorRT-LLM/pull/22167) |
| `tests/unittest/_torch/modeling/test_musespark_open_omni_merge.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#22167](https://github.com/NVIDIA/TensorRT-LLM/pull/22167) |
| `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042), [#22167](https://github.com/NVIDIA/TensorRT-LLM/pull/22167), [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334), [#23544](https://github.com/NVIDIA/TensorRT-LLM/pull/23544) |
| `tests/unittest/_torch/modeling/test_musespark_open_omni_weights.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tests/unittest/_torch/modeling/test_musespark_open_pre_expert_quant.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_router_projection.py` | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) |
| `tests/unittest/_torch/modeling/test_musespark_open_tower_load.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tests/unittest/_torch/modeling/test_musespark_open_vision_admission.py` | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) |
| `tests/unittest/llmapi/apps/test_musespark_chat_template.py` | [#21049](https://github.com/NVIDIA/TensorRT-LLM/pull/21049) |
| `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` | [#21049](https://github.com/NVIDIA/TensorRT-LLM/pull/21049), [#22185](https://github.com/NVIDIA/TensorRT-LLM/pull/22185) |
| `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` | [#21049](https://github.com/NVIDIA/TensorRT-LLM/pull/21049), [#22711](https://github.com/NVIDIA/TensorRT-LLM/pull/22711) |
| `tests/unittest/llmapi/test_musespark_open_tokenizer.py` | [#20643](https://github.com/NVIDIA/TensorRT-LLM/pull/20643) |
| `tests/unittest/llmapi/test_musespark_reasoning_parser.py` | [#21049](https://github.com/NVIDIA/TensorRT-LLM/pull/21049) |

## PR Coverage Summary

- Git timeline checked through [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8) on 2026-12-12
- Git-traced PRs: 20
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 20
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-26 | [#20643](https://github.com/NVIDIA/TensorRT-LLM/pull/20643) | merged | [TRTLLM-17144][feat] Load the Muse Spark Open (muse_spark) config | `tensorrt_llm/_torch/configs/musespark_open.py`, `tests/unittest/llmapi/test_musespark_open_tokenizer.py`, `tests/unittest/_torch/modeling/test_musespark_open_config.py` |
| 2026-10-30 | [#21042](https://github.com/NVIDIA/TensorRT-LLM/pull/21042) | merged | [TRTLLM-17145][feat] Add the Muse Spark Open model | `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`, `tensorrt_llm/_torch/models/musespark_open_vision_processing.py`, `tensorrt_llm/_torch/models/modeling_musespark_open.py` |
| 2026-11-10 | [#21356](https://github.com/NVIDIA/TensorRT-LLM/pull/21356) | merged | [TRTLLM-17146][feat] Add the Muse Spark Open decoder fast paths | `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py`, `tensorrt_llm/_torch/models/musespark_open_kernels.py`, `tensorrt_llm/_torch/models/modeling_musespark_open.py` |
| 2026-11-11 | [#21049](https://github.com/NVIDIA/TensorRT-LLM/pull/21049) | merged | [TRTLLM-17136][feat] Serve Muse Spark Open: reasoning and tool parsers, effort scale, native tools | `tests/unittest/llmapi/apps/test_musespark_tool_parser.py`, `tensorrt_llm/serve/tool_parser/musespark_parser.py`, `tests/unittest/llmapi/test_musespark_reasoning_parser.py` |
| 2026-11-15 | [#21778](https://github.com/NVIDIA/TensorRT-LLM/pull/21778) | merged | [TRTLLM-14954][feat] Add MoeConfig.tactic to pin a MoE implementation by its id | `tensorrt_llm/_torch/models/modeling_musespark_open.py`, `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py` |
| 2026-11-15 | [#22055](https://github.com/NVIDIA/TensorRT-LLM/pull/22055) | merged | [None][fix] Stabilize MPI startup, readiness and CI tests | `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py`, `tensorrt_llm/serve/disagg_coordinator.py`, `cpp/tensorrt_llm/runtime/utils/mpiUtils.cpp` |
| 2026-11-16 | [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802) | merged | [None][feat] Let users choose the attention backend for each multimodal encoder | `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` |
| 2026-11-17 | [#22226](https://github.com/NVIDIA/TensorRT-LLM/pull/22226) | merged | [None][test] Enable additional Pyrefly diagnostics for tests and fix reported errors | `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py`, `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py`, `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` |
| 2026-11-17 | [#20711](https://github.com/NVIDIA/TensorRT-LLM/pull/20711) | merged | [TRTLLM-16725][refactor] BREAKING: Simplify ModelLoader.load() and move its helpers to models/checkpoints | `tests/unittest/_torch/modeling/test_modeling_musespark_open.py`, `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py`, `tensorrt_llm/_torch/models/checkpoints/gms/model_loading.py` |
| 2026-11-17 | [#22166](https://github.com/NVIDIA/TensorRT-LLM/pull/22166) | merged | [TRTLLM-17166][doc] Add the Muse Spark Open deployment guides and examples | `examples/configs/curated/musespark-open.yaml`, `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `examples/musespark_open/README.md` |
| 2026-11-19 | [#22498](https://github.com/NVIDIA/TensorRT-LLM/pull/22498) | merged | [TRTLLM-17991][doc] Muse Spark Open: agentic (AgentX) serving recipes for GB300 | `examples/configs/curated/musespark-open-agentic-max-throughput.yaml`, `examples/configs/curated/musespark-open-agentic-balanced.yaml`, `examples/configs/curated/musespark-open.yaml` |
| 2026-11-23 | [#22185](https://github.com/NVIDIA/TensorRT-LLM/pull/22185) | merged | [None][feat] Mistral-native serving: Tekken tokenizer fixes, guided decoding and mistral-common rendering | `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py`, `tensorrt_llm/_torch/models/checkpoints/mistral/tokenizer.py`, `tensorrt_llm/_torch/models/modeling_mistral.py` |
| 2026-11-25 | [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334) | merged | [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs | `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`, `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` |
| 2026-11-30 | [#22711](https://github.com/NVIDIA/TensorRT-LLM/pull/22711) | merged | [#22709][fix] MuseSpark tool parser: scan a whitespace run once in the header patterns | `tests/unittest/llmapi/apps/test_musespark_tool_parser.py`, `tensorrt_llm/serve/tool_parser/musespark_parser.py` |
| 2026-12-01 | [#22167](https://github.com/NVIDIA/TensorRT-LLM/pull/22167) | merged | [TRTLLM-17160][test] Run Muse Spark Open's accuracy gate and four-rank MoE tests on GB300 | `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py`, `tests/integration/defs/accuracy/test_musespark_open.py`, `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py` |
| 2026-12-04 | [#23278](https://github.com/NVIDIA/TensorRT-LLM/pull/23278) | merged | [https://nvbugs/7185580][fix] Keep default NCCL graphUsageMode in getComm to allow graph/eager mixing | `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `cpp/tensorrt_llm/common/ncclCommUtils.cpp` |
| 2026-12-04 | [#23239](https://github.com/NVIDIA/TensorRT-LLM/pull/23239) | merged | [TRTLLM-17165][doc] Muse Spark Open: B200 (SM100) results and limits | `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `tests/integration/defs/accuracy/test_musespark_open.py` |
| 2026-12-11 | [#22954](https://github.com/NVIDIA/TensorRT-LLM/pull/22954) | merged | [TRTLLM-18260][feat] Serve the System One and OpenAI Decisions text APIs | `tensorrt_llm/serve/extensions/musespark.py` |
| 2026-12-11 | [#23635](https://github.com/NVIDIA/TensorRT-LLM/pull/23635) | merged | [TRTLLM-18344][test] Add Muse Spark Open two-node stress coverage | `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml` |
| 2026-12-11 | [#23544](https://github.com/NVIDIA/TensorRT-LLM/pull/23544) | merged | [TRTLLM-17994][fix] Muse Spark Open: pass the drafter's inputs through the multimodal wrapper and opt into breakable prefill graphs | `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`, `tensorrt_llm/_torch/models/musespark_open_vision.py`, `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` |

## Per-PR Diff Audit Cards

### PR #20643 - [TRTLLM-17144][feat] Load the Muse Spark Open (muse_spark) config

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20643
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/musespark_open.py`, `tests/unittest/_torch/modeling/test_musespark_open_config.py`, `tests/unittest/llmapi/test_musespark_open_tokenizer.py`; associated commits `3f83defd8c61`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +1222/-0, 1253 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/configs/musespark_open.py` added +791/-0 (791 lines); hunks: -0,0 +1,791; symbols: MuseSparkOpenVisionConfig, __init__, full_attention_layers, from_hf, touching `MuseSparkOpenVisionConfig, __init__, full_attention_layers`; `tests/unittest/llmapi/test_musespark_open_tokenizer.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: fibonacci, checkpoint_dir, tokenizer, test_the_chat_template_comes_from_the_checkpoint_file, touching `fibonacci, checkpoint_dir, tokenizer`; `tests/unittest/_torch/modeling/test_musespark_open_config.py` added +278/-0 (278 lines); hunks: -0,0 +1,278; symbols: open_format_config_dict, test_from_open_format_reproduces_flat_config, _only_the_last_layer_is_nope, test_from_open_format_rejects_semantic_changes, touching `open_format_config_dict, test_from_open_format_reproduces_flat_config, _only_the_last_layer_is_nope`.
- Code diff details:
  - `tensorrt_llm/_torch/configs/musespark_open.py` added +791/-0 (791 lines); hunks: -0,0 +1,791; symbols: MuseSparkOpenVisionConfig, __init__, full_attention_layers, from_hf
  - `tests/unittest/llmapi/test_musespark_open_tokenizer.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: fibonacci, checkpoint_dir, tokenizer, test_the_chat_template_comes_from_the_checkpoint_file
  - `tests/unittest/_torch/modeling/test_musespark_open_config.py` added +278/-0 (278 lines); hunks: -0,0 +1,278; symbols: open_format_config_dict, test_from_open_format_reproduces_flat_config, _only_the_last_layer_is_nope, test_from_open_format_rejects_semantic_changes
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/configs/musespark_open.py
@@ -0,0 +1,791 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/llmapi/test_musespark_open_tokenizer.py
@@ -0,0 +1,143 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/modeling/test_musespark_open_config.py
@@ -0,0 +1,278 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/configs/musespark_open.py` added +791/-0
  - tests: `tests/unittest/llmapi/test_musespark_open_tokenizer.py` added +143/-0; `tests/unittest/_torch/modeling/test_musespark_open_config.py` added +278/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/llmapi/test_musespark_open_tokenizer.py`, `tests/unittest/_torch/modeling/test_musespark_open_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21042 - [TRTLLM-17145][feat] Add the Muse Spark Open model

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21042
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_format.py`, `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_musespark_open.py`, `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`, `tensorrt_llm/_torch/models/musespark_open_audio.py` and 21 files; associated commits `a0cf14291038`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +13159/-5, 13246 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` added +1379/-0 (1379 lines); hunks: -0,0 +1,1379; symbols: directly, MuseSparkInputProcessor, __init__, processor, touching `directly, MuseSparkInputProcessor, __init__`; `tensorrt_llm/_torch/models/musespark_open_vision_processing.py` added +1156/-0 (1156 lines); hunks: -0,0 +1,1156; symbols: VisionPreprocessError, MuseSparkOpenPreprocessConfig, token_patch, patch_dim, touching `VisionPreprocessError, MuseSparkOpenPreprocessConfig, token_patch`; `tensorrt_llm/_torch/models/modeling_musespark_open.py` added +1002/-0 (1002 lines); hunks: -0,0 +1,1002; symbols: nvtx_layer_ranges_enabled, LayerNvtx, __init__, __call__, touching `nvtx_layer_ranges_enabled, LayerNvtx, __init__`; `tensorrt_llm/_torch/models/musespark_open_vision.py` added +986/-0 (986 lines); hunks: -0,0 +1,986; symbols: _gelu_exact, precompute_rope_freqs_cis, apply_rope_2d, _window_geometry, touching `_gelu_exact, precompute_rope_freqs_cis, apply_rope_2d`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` added +1379/-0 (1379 lines); hunks: -0,0 +1,1379; symbols: directly, MuseSparkInputProcessor, __init__, processor
  - `tensorrt_llm/_torch/models/musespark_open_vision_processing.py` added +1156/-0 (1156 lines); hunks: -0,0 +1,1156; symbols: VisionPreprocessError, MuseSparkOpenPreprocessConfig, token_patch, patch_dim
  - `tensorrt_llm/_torch/models/modeling_musespark_open.py` added +1002/-0 (1002 lines); hunks: -0,0 +1,1002; symbols: nvtx_layer_ranges_enabled, LayerNvtx, __init__, __call__
  - `tensorrt_llm/_torch/models/musespark_open_vision.py` added +986/-0 (986 lines); hunks: -0,0 +1,986; symbols: _gelu_exact, precompute_rope_freqs_cis, apply_rope_2d, _window_geometry
  - `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_weight_mapper.py` added +871/-0 (871 lines); hunks: -0,0 +1,871; symbols: WeightAccounting, __init__, ignored_perception, summary
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_musespark_open_omni.py
@@ -0,0 +1,1379 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/musespark_open_vision_processing.py
@@ -0,0 +1,1156 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/modeling_musespark_open.py
@@ -0,0 +1,1002 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` added +1379/-0; `tensorrt_llm/_torch/models/musespark_open_vision_processing.py` added +1156/-0; `tensorrt_llm/_torch/models/modeling_musespark_open.py` added +1002/-0; `tensorrt_llm/_torch/models/musespark_open_vision.py` added +986/-0; `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_weight_mapper.py` added +871/-0; `tensorrt_llm/_torch/models/musespark_open_audio.py` added +427/-0
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` added +1666/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21356 - [TRTLLM-17146][feat] Add the Muse Spark Open decoder fast paths

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21356
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_musespark_open.py`, `tensorrt_llm/_torch/models/musespark_open_boundary.py`, `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py`, `tensorrt_llm/_torch/models/musespark_open_kernels.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open.py` and 19 files; associated commits `36ef46d2530d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +5364/-57, 5662 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py` added +989/-0 (989 lines); hunks: -0,0 +1,989; symbols: _dsl_version_supported, _pdl_enabled, _asm, _u32, touching `_dsl_version_supported, _pdl_enabled, _asm`; `tensorrt_llm/_torch/models/musespark_open_kernels.py` added +598/-0 (598 lines); hunks: -0,0 +1,598; symbols: _post_expert_norm_combine_kernel, post_expert_norm_combine_supported, post_expert_norm_combine, _gated_residual_after_rmsnorm_kernel, touching `_post_expert_norm_combine_kernel, post_expert_norm_combine_supported, post_expert_norm_combine`; `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +409/-43 (452 lines); hunks: -26,19 +26,29; -49,17 +59,23; symbols: post_expert_norm_combine, _routing_weights, requires_separated_routing, apply, touching `post_expert_norm_combine, _routing_weights, requires_separated_routing`; `tensorrt_llm/_torch/models/musespark_open_boundary.py` added +340/-0 (340 lines); hunks: -0,0 +1,340; symbols: _float_bits, _ClusterBoundaryKernel, __init__, __call__, touching `_float_bits, _ClusterBoundaryKernel, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py` added +989/-0 (989 lines); hunks: -0,0 +1,989; symbols: _dsl_version_supported, _pdl_enabled, _asm, _u32
  - `tensorrt_llm/_torch/models/musespark_open_kernels.py` added +598/-0 (598 lines); hunks: -0,0 +1,598; symbols: _post_expert_norm_combine_kernel, post_expert_norm_combine_supported, post_expert_norm_combine, _gated_residual_after_rmsnorm_kernel
  - `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +409/-43 (452 lines); hunks: -26,19 +26,29; -49,17 +59,23; symbols: post_expert_norm_combine, _routing_weights, requires_separated_routing, apply
  - `tensorrt_llm/_torch/models/musespark_open_boundary.py` added +340/-0 (340 lines); hunks: -0,0 +1,340; symbols: _float_bits, _ClusterBoundaryKernel, __init__, __call__
  - `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` added +423/-0 (423 lines); hunks: -0,0 +1,423; symbols: _run_rank, _on_every_rank, _check_call, _all_ranks
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/musespark_open_finalize_ar.py
@@ -0,0 +1,989 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/musespark_open_kernels.py
@@ -0,0 +1,598 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/modeling_musespark_open.py
@@ -26,19 +26,29 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py` added +989/-0; `tensorrt_llm/_torch/models/musespark_open_kernels.py` added +598/-0; `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +409/-43; `tensorrt_llm/_torch/models/musespark_open_boundary.py` added +340/-0
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` added +423/-0; `tests/unittest/_torch/modeling/test_musespark_open_finalize_allreduce.py` added +384/-0; `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py` added +330/-0; `tests/unittest/_torch/modeling/test_musespark_open_boundary_fusion.py` added +287/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py`, `tests/unittest/_torch/modeling/test_musespark_open_finalize_allreduce.py`, `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py`, `tests/unittest/_torch/modeling/test_musespark_open_boundary_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21049 - [TRTLLM-17136][feat] Serve Muse Spark Open: reasoning and tool parsers, effort scale, native tools

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21049
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/llmapi/reasoning/musespark.py`, `tensorrt_llm/serve/extensions/musespark.py`, `tensorrt_llm/serve/tool_parser/musespark_parser.py`, `tests/unittest/llmapi/apps/test_musespark_chat_template.py`, `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` and 7 files; associated commits `2e652e9280dd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +3952/-68, 4439 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` added +746/-0 (746 lines); hunks: -0,0 +1,746; symbols: musespark_block, musespark_invoke, musespark_sample_tools, musespark_parser, touching `musespark_block, musespark_invoke, musespark_sample_tools`; `tensorrt_llm/serve/tool_parser/musespark_parser.py` added +617/-0 (617 lines); hunks: -0,0 +1,617; symbols: _declared_schema, _admits_null, _parse_param_value, MuseSparkToolParser, touching `_declared_schema, _admits_null, _parse_param_value`; `tests/unittest/llmapi/test_musespark_reasoning_parser.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: musespark_make_parser, musespark_stream_chunks, test_musespark_parse, test_musespark_parse_resets_state, touching `musespark_make_parser, musespark_stream_chunks, test_musespark_parse`; `tensorrt_llm/llmapi/reasoning/musespark.py` added +401/-0 (401 lines); hunks: -0,0 +1,401; symbols: MuseSparkReasoningParser, __init__, _reset, _partial_suffix_len, touching `MuseSparkReasoningParser, __init__, _reset`.
- Code diff details:
  - `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` added +746/-0 (746 lines); hunks: -0,0 +1,746; symbols: musespark_block, musespark_invoke, musespark_sample_tools, musespark_parser
  - `tensorrt_llm/serve/tool_parser/musespark_parser.py` added +617/-0 (617 lines); hunks: -0,0 +1,617; symbols: _declared_schema, _admits_null, _parse_param_value, MuseSparkToolParser
  - `tests/unittest/llmapi/test_musespark_reasoning_parser.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: musespark_make_parser, musespark_stream_chunks, test_musespark_parse, test_musespark_parse_resets_state
  - `tensorrt_llm/llmapi/reasoning/musespark.py` added +401/-0 (401 lines); hunks: -0,0 +1,401; symbols: MuseSparkReasoningParser, __init__, _reset, _partial_suffix_len
  - `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` added +524/-0 (524 lines); hunks: -0,0 +1,524; symbols: make_request, TestReasoningEffortSchema, test_all_supported_efforts_accepted, test_unknown_effort_rejected
- Key code excerpts:

```diff
diff -- tests/unittest/llmapi/apps/test_musespark_tool_parser.py
@@ -0,0 +1,746 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/serve/tool_parser/musespark_parser.py
@@ -0,0 +1,617 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Tool parser for the MuseSpark `<atem:function_calls>` format.
+Behavior follows the reference implementation's tool parser; each
+deliberate deviation from it has a case in
+`tests/unittest/llmapi/apps/test_musespark_tool_parser.py`.
diff -- tests/unittest/llmapi/test_musespark_reasoning_parser.py
@@ -0,0 +1,505 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` added +746/-0; `tests/unittest/llmapi/test_musespark_reasoning_parser.py` added +505/-0; `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` added +524/-0; `tests/unittest/llmapi/apps/test_musespark_chat_template.py` added +208/-0
  - runtime: `tensorrt_llm/serve/tool_parser/musespark_parser.py` added +617/-0; `tensorrt_llm/llmapi/reasoning/musespark.py` added +401/-0; `tensorrt_llm/serve/extensions/musespark.py` added +120/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/llmapi/apps/test_musespark_tool_parser.py`, `tests/unittest/llmapi/test_musespark_reasoning_parser.py`, `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py`, `tests/unittest/llmapi/apps/test_musespark_chat_template.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21778 - [TRTLLM-14954][feat] Add MoeConfig.tactic to pin a MoE implementation by its id

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21778
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_musespark_open.py`, `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py`; associated commits `ef83ce246944`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 67 files, +6951/-1349, 10831 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +57/-20 (77 lines); hunks: -37,7 +37,6; -608,6 +607,50 @@ def forward(; symbols: forward, _is_quant_excluded_layer, _quant_excluded_layer_moe_backend, _warn_tactic_skips_quant_excluded_layers, touching `forward, _is_quant_excluded_layer, _quant_excluded_layer_moe_backend`; `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py` modified +95/-4 (99 lines); hunks: -6,7 +6,8; -15,6 +16,7; symbols: _scheduler, test_the_moe_registers_its_finalize_when_it_creates_the_experts, _capture_create_moe, create_moe, touching `_scheduler, test_the_moe_registers_its_finalize_when_it_creates_the_experts, _capture_create_moe`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +57/-20 (77 lines); hunks: -37,7 +37,6; -608,6 +607,50 @@ def forward(; symbols: forward, _is_quant_excluded_layer, _quant_excluded_layer_moe_backend, _warn_tactic_skips_quant_excluded_layers
  - `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py` modified +95/-4 (99 lines); hunks: -6,7 +6,8; -15,6 +16,7; symbols: _scheduler, test_the_moe_registers_its_finalize_when_it_creates_the_experts, _capture_create_moe, create_moe
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_musespark_open.py
@@ -37,7 +37,6 @@
-import copy
@@ -608,6 +607,50 @@ def forward(
+def _is_quant_excluded_layer(model_config: ModelConfig, layer_idx: int) -> bool:
+    """Whether the checkpoint leaves layer ``layer_idx`` unquantized; it
+    quant-excludes whole layers ("layers.0." in exclude_modules)."""
+    quant_config = model_config.quant_config
diff -- tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py
@@ -6,7 +6,8 @@
-scheduler calls, and the output shape, none of which needs a device.
+scheduler calls, and the output shape, none of which needs a device. So is
+the model config the MoE creates the experts of a quant-excluded layer with.
@@ -15,6 +16,7 @@
+from tensorrt_llm._torch.model_config import ModelConfig
@@ -23,6 +25,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +57/-20
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py` modified +95/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22055 - [None][fix] Stabilize MPI startup, readiness and CI tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22055
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py`; associated commits `8abdc291c375`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +1786/-1211, 3825 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py` modified +13/-23 (36 lines); hunks: -1,6 +1,18; -10,9 +22,6; symbols: test_modules_import_without_cute_dsl, recorded, touching `test_modules_import_without_cute_dsl, recorded`; `tensorrt_llm/serve/disagg_coordinator.py` modified +48/-13 (61 lines); hunks: -83,6 +83,7; -547,6 +548,8 @@ def __init__(; symbols: coordinator_reservation_timeout, __init__, session, start, touching `coordinator_reservation_timeout, __init__, session`; `cpp/tensorrt_llm/runtime/utils/mpiUtils.cpp` modified +18/-2 (20 lines); hunks: -24,6 +24,7; -96,7 +97,7 @@ MPI_Op getMpiOp(MpiOp op).
- Code diff details:
  - `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py` modified +13/-23 (36 lines); hunks: -1,6 +1,18; -10,9 +22,6; symbols: test_modules_import_without_cute_dsl, recorded
  - `tensorrt_llm/serve/disagg_coordinator.py` modified +48/-13 (61 lines); hunks: -83,6 +83,7; -547,6 +548,8 @@ def __init__(; symbols: coordinator_reservation_timeout, __init__, session, start
  - `cpp/tensorrt_llm/runtime/utils/mpiUtils.cpp` modified +18/-2 (20 lines); hunks: -24,6 +24,7; -96,7 +97,7 @@ MPI_Op getMpiOp(MpiOp op)
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py
@@ -1,6 +1,18 @@
-"""Single-process contracts of the finalize+all-reduce module: imports, input checks, release order.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- tensorrt_llm/serve/disagg_coordinator.py
@@ -83,6 +83,7 @@
+COORDINATOR_READINESS_TIMEOUT_S = 5.0
@@ -547,6 +548,8 @@ def __init__(
+        self._refresh_task: Optional[asyncio.Task[bool]] = None
+        self._stopping = False
@@ -599,6 +602,7 @@ def session(self) -> aiohttp.ClientSession:
+        self._stopping = False
diff -- cpp/tensorrt_llm/runtime/utils/mpiUtils.cpp
@@ -24,6 +24,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py` modified +13/-23
  - runtime: `tensorrt_llm/serve/disagg_coordinator.py` modified +48/-13; `cpp/tensorrt_llm/runtime/utils/mpiUtils.cpp` modified +18/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20802 - [None][feat] Let users choose the attention backend for each multimodal encoder

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20802
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`; associated commits `ed33911e7de4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +1097/-14, 1633 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +4/-0 (4 lines); hunks: -1160,6 +1160,10 @@ class MuseSparkForConditionalGeneration(MultimodalModelMi...; symbols: MuseSparkForConditionalGeneration, touching `MuseSparkForConditionalGeneration`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +4/-0 (4 lines); hunks: -1160,6 +1160,10 @@ class MuseSparkForConditionalGeneration(MultimodalModelMi...; symbols: MuseSparkForConditionalGeneration
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_musespark_open_omni.py
@@ -1160,6 +1160,10 @@ class MuseSparkForConditionalGeneration(MultimodalModelMixin, PreTrainedModel):
+    # The vision tower derives its backend from the decoder's, and the audio
+    # tower is plain PyTorch; neither applies encoder overrides.
+    supported_encoder_attention_backends = {"vision": frozenset(), "audio": frozenset()}
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22226 - [None][test] Enable additional Pyrefly diagnostics for tests and fix reported errors

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22226
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py`, `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py`, `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py`; associated commits `e80e20de35fd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 111 files, +858/-1097, 3389 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py` modified +12/-3 (15 lines); hunks: -128,7 +128,10 @@ def _random_sequences(rank, mapping):; -180,7 +183,10 @@ def _delayed_ranks(rank, mapping, pattern):; symbols: _random_sequences, _delayed_ranks, _two_workspaces, touching `_random_sequences, _delayed_ranks, _two_workspaces`; `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py` modified +7/-1 (8 lines); hunks: -173,7 +173,13 @@ def test_sorted_routing_matches_an_argmax_reference_on_muta...; symbols: test_sorted_routing_matches_an_argmax_reference_on_mutable_inputs, touching `test_sorted_routing_matches_an_argmax_reference_on_mutable_inputs`; `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` modified +2/-2 (4 lines); hunks: -402,14 +402,14 @@ def _drop_after_enqueue(rank, mapping):; symbols: _drop_after_enqueue, touching `_drop_after_enqueue`; `tensorrt_llm/inputs/registry.py` modified +11/-5 (16 lines); hunks: -22,9 +22,8; -1462,13 +1461,20 @@ def maybe_compute_mm_embed_cumsum(; symbols: maybe_compute_mm_embed_cumsum, _InputProcessorCallable, __call__, create_input_processor_with_hash, touching `maybe_compute_mm_embed_cumsum, _InputProcessorCallable, __call__`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py` modified +12/-3 (15 lines); hunks: -128,7 +128,10 @@ def _random_sequences(rank, mapping):; -180,7 +183,10 @@ def _delayed_ranks(rank, mapping, pattern):; symbols: _random_sequences, _delayed_ranks, _two_workspaces
  - `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py` modified +7/-1 (8 lines); hunks: -173,7 +173,13 @@ def test_sorted_routing_matches_an_argmax_reference_on_muta...; symbols: test_sorted_routing_matches_an_argmax_reference_on_mutable_inputs
  - `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` modified +2/-2 (4 lines); hunks: -402,14 +402,14 @@ def _drop_after_enqueue(rank, mapping):; symbols: _drop_after_enqueue
  - `tensorrt_llm/inputs/registry.py` modified +11/-5 (16 lines); hunks: -22,9 +22,8; -1462,13 +1461,20 @@ def maybe_compute_mm_embed_cumsum(; symbols: maybe_compute_mm_embed_cumsum, _InputProcessorCallable, __call__, create_input_processor_with_hash
  - `tensorrt_llm/_torch/pyexecutor/sampler/__init__.py` modified +7/-0 (7 lines); hunks: -61,6 +61,13
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py
@@ -128,7 +128,10 @@ def _random_sequences(rank, mapping):
-            expected = [_reference(nccl, *call, tokens) for call, tokens in calls]
+            expected = [
+                _reference(nccl, call_gemm, call_indices, call_weights, call_norm, tokens)
+                for (call_gemm, call_indices, call_weights, call_norm), tokens in calls
+            ]
@@ -180,7 +183,10 @@ def _delayed_ranks(rank, mapping, pattern):
diff -- tests/unittest/_torch/modeling/test_musespark_open_full_routing.py
@@ -173,7 +173,13 @@ def test_sorted_routing_matches_an_argmax_reference_on_mutable_inputs(tokens):
-            logits, bias, *expected, 1e-6, EXPERTS=256, num_warps=4
+            logits,
+            bias,
+            *expected,
+            1e-6,
+            EXPERTS=256,
diff -- tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py
@@ -402,14 +402,14 @@ def _drop_after_enqueue(rank, mapping):
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py` modified +12/-3; `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py` modified +7/-1; `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` modified +2/-2
  - runtime: `tensorrt_llm/inputs/registry.py` modified +11/-5; `tensorrt_llm/_torch/pyexecutor/sampler/__init__.py` modified +7/-0; `tensorrt_llm/runtime/kv_cache_manager_v2/__init__.pyi` modified +2/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py`, `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py`, `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20711 - [TRTLLM-16725][refactor] BREAKING: Simplify ModelLoader.load() and move its helpers to models/checkpoints

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20711
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_musespark_open.py`; associated commits `2978f8c57ed4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +3115/-2572, 7736 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_musespark_open.py` modified +4/-4 (8 lines); hunks: -241,12 +241,12 @@ def __init__(self):; symbols: __init__, test_frozen_constant_cache_fills_from_either_loader_walk, touching `__init__, test_frozen_constant_cache_fills_from_either_loader_walk`; `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py` added +624/-0 (624 lines); hunks: -0,0 +1,624; symbols: _with_fp8_block_scale_weights, name, get_speculative_mode_name, get_post_transform_transfer_scope, touching `_with_fp8_block_scale_weights, name, get_speculative_mode_name`; `tensorrt_llm/_torch/models/checkpoints/gms/model_loading.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: GmsLoadResult, load_gms_weights, _load_gms_writer_weights, _load_gms_writer_draft_weights, touching `GmsLoadResult, load_gms_weights, _load_gms_writer_weights`; `tensorrt_llm/_torch/models/checkpoints/memory_init.py` added +247/-0 (247 lines); hunks: -0,0 +1,247; symbols: create_model_with_meta_tensors, allocate_model_on_cuda, init_meta_tensors_on_cuda, _init_meta_tensor_on_cuda, touching `create_model_with_meta_tensors, allocate_model_on_cuda, init_meta_tensors_on_cuda`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_musespark_open.py` modified +4/-4 (8 lines); hunks: -241,12 +241,12 @@ def __init__(self):; symbols: __init__, test_frozen_constant_cache_fills_from_either_loader_walk
  - `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py` added +624/-0 (624 lines); hunks: -0,0 +1,624; symbols: _with_fp8_block_scale_weights, name, get_speculative_mode_name, get_post_transform_transfer_scope
  - `tensorrt_llm/_torch/models/checkpoints/gms/model_loading.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: GmsLoadResult, load_gms_weights, _load_gms_writer_weights, _load_gms_writer_draft_weights
  - `tensorrt_llm/_torch/models/checkpoints/memory_init.py` added +247/-0 (247 lines); hunks: -0,0 +1,247; symbols: create_model_with_meta_tensors, allocate_model_on_cuda, init_meta_tensors_on_cuda, _init_meta_tensor_on_cuda
  - `tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py` modified +144/-89 (233 lines); hunks: -103,6 +103,14 @@ class _CheckpointIOStatus:; -177,6 +185,28 @@ def checkpoint_io_policy(self) -> CheckpointIOPolicy:; symbols: _CheckpointIOStatus, checkpoint_io_policy, last_checkpoint_io_status, record_session_timings
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_musespark_open.py
@@ -241,12 +241,12 @@ def __init__(self):
-    `ModelLoader` has two post-load walks and they look up *different* names
-    (`pyexecutor/model_loader.py`):
+    The model loader has two post-load walks and they look up *different*
+    names (`models/checkpoints/model_hooks.py`):
-    * `_walk_full_post_load` looks up `post_load_weights`. This is the
+    * `walk_full_post_load` looks up `post_load_weights`. This is the
diff -- tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py
@@ -0,0 +1,624 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/checkpoints/gms/model_loading.py
@@ -0,0 +1,485 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_musespark_open.py` modified +4/-4
  - runtime: `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py` added +624/-0; `tensorrt_llm/_torch/models/checkpoints/gms/model_loading.py` added +485/-0; `tensorrt_llm/_torch/models/checkpoints/memory_init.py` added +247/-0; `tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py` modified +144/-89; `tensorrt_llm/_torch/models/checkpoints/model_hooks.py` added +109/-0; `tensorrt_llm/_torch/models/checkpoints/hf/checkpoint_loader.py` modified +39/-26
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_musespark_open.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22166 - [TRTLLM-17166][doc] Add the Muse Spark Open deployment guides and examples

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22166
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `docs/source/deployment-guide/deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md`, `examples/configs/curated/musespark-open.yaml`, `examples/musespark_open/README.md`, `examples/musespark_open/spec_dflash.yaml`; associated commits `39f06858fe3b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +620/-2, 683 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/configs/curated/musespark-open.yaml` added +31/-0 (31 lines); hunks: -0,0 +1,31; `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` added +317/-0 (317 lines); hunks: -0,0 +1,317; `examples/musespark_open/README.md` added +117/-0 (117 lines); hunks: -0,0 +1,117; `docs/source/deployment-guide/deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md` added +57/-0 (57 lines); hunks: -0,0 +1,57.
- Code diff details:
  - `examples/configs/curated/musespark-open.yaml` added +31/-0 (31 lines); hunks: -0,0 +1,31
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` added +317/-0 (317 lines); hunks: -0,0 +1,317
  - `examples/musespark_open/README.md` added +117/-0 (117 lines); hunks: -0,0 +1,117
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md` added +57/-0 (57 lines); hunks: -0,0 +1,57
  - `examples/musespark_open/spec_dflash.yaml` added +17/-0 (17 lines); hunks: -0,0 +1,17
- Key code excerpts:

```diff
diff -- examples/configs/curated/musespark-open.yaml
@@ -0,0 +1,31 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Muse Spark Open (816B-A42B) aggregated serving configuration, validated on
+# a single GB300 NVL node (4 GPUs, TP4/EP4). Pass to trtllm-serve with
+# --config. See ../../../docs/source/deployment-guide/
diff -- docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md
@@ -0,0 +1,317 @@
+<!--
+SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+SPDX-License-Identifier: Apache-2.0
+-->
+# Deployment Guide for Muse Spark Open on TensorRT LLM - Blackwell
+## Introduction
diff -- examples/musespark_open/README.md
@@ -0,0 +1,117 @@
```

- Extracted files (not manually reviewed):
  - docs: `examples/configs/curated/musespark-open.yaml` added +31/-0; `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` added +317/-0; `examples/musespark_open/README.md` added +117/-0; `docs/source/deployment-guide/deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md` added +57/-0; `examples/musespark_open/spec_dflash.yaml` added +17/-0
- Risk and verification: The matched documentation or recipe is in `examples/configs/curated/musespark-open.yaml`, `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `examples/musespark_open/README.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #22498 - [TRTLLM-17991][doc] Muse Spark Open: agentic (AgentX) serving recipes for GB300

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22498
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `examples/configs/curated/musespark-open-agentic-balanced.yaml`, `examples/configs/curated/musespark-open-agentic-max-throughput.yaml`, `examples/configs/curated/musespark-open.yaml`, `examples/musespark_open/README.md`; associated commits `c5fab589a249`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +242/-7, 299 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/configs/curated/musespark-open-agentic-max-throughput.yaml` added +62/-0 (62 lines); hunks: -0,0 +1,62; `examples/configs/curated/musespark-open-agentic-balanced.yaml` added +61/-0 (61 lines); hunks: -0,0 +1,61; `examples/configs/curated/musespark-open.yaml` modified +0/-6 (6 lines); hunks: -7,14 +7,10; -26,6 +22,4 @@ kv_cache_config:; `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +93/-1 (94 lines); hunks: -40,6 +40,7 @@ The examples below use `/path/to/musespark-open-checkpoint` —...; -74,7 +75,7 @@ If you want to use latest main branch, you can choose to build....
- Code diff details:
  - `examples/configs/curated/musespark-open-agentic-max-throughput.yaml` added +62/-0 (62 lines); hunks: -0,0 +1,62
  - `examples/configs/curated/musespark-open-agentic-balanced.yaml` added +61/-0 (61 lines); hunks: -0,0 +1,61
  - `examples/configs/curated/musespark-open.yaml` modified +0/-6 (6 lines); hunks: -7,14 +7,10; -26,6 +22,4 @@ kv_cache_config:
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +93/-1 (94 lines); hunks: -40,6 +40,7 @@ The examples below use `/path/to/musespark-open-checkpoint` —...; -74,7 +75,7 @@ If you want to use latest main branch, you can choose to build...
  - `examples/musespark_open/README.md` modified +14/-0 (14 lines); hunks: -99,6 +99,20 @@ Model-free suffix-automaton (SA) drafting is also available;...
- Key code excerpts:

```diff
diff -- examples/configs/curated/musespark-open-agentic-max-throughput.yaml
@@ -0,0 +1,62 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Muse Spark Open (816B-A42B) on one GB300 NVL node (4 GPUs, TP4/EP4) for agentic workloads:
+# long multi-turn contexts (up to 1M tokens) where each request mostly extends an earlier one.
+# Max-throughput recipe, measured with the AgentX benchmark at 48 concurrent sessions.
diff -- examples/configs/curated/musespark-open-agentic-balanced.yaml
@@ -0,0 +1,61 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Muse Spark Open (816B-A42B) on one GB300 NVL node (4 GPUs, TP4/EP4) for agentic workloads:
+# long multi-turn contexts (up to 1M tokens) where each request mostly extends an earlier one.
+# Balanced recipe, measured with the AgentX benchmark at 24 concurrent sessions.
diff -- examples/configs/curated/musespark-open.yaml
@@ -7,14 +7,10 @@
```

- Extracted files (not manually reviewed):
  - docs: `examples/configs/curated/musespark-open-agentic-max-throughput.yaml` added +62/-0; `examples/configs/curated/musespark-open-agentic-balanced.yaml` added +61/-0; `examples/configs/curated/musespark-open.yaml` modified +0/-6; `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +93/-1; `examples/musespark_open/README.md` modified +14/-0
- Risk and verification: The matched documentation or recipe is in `examples/configs/curated/musespark-open-agentic-max-throughput.yaml`, `examples/configs/curated/musespark-open-agentic-balanced.yaml`, `examples/configs/curated/musespark-open.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #22185 - [None][feat] Mistral-native serving: Tekken tokenizer fixes, guided decoding and mistral-common rendering

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22185
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py`; associated commits `4afab34153f2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +4076/-277, 5685 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` modified +3/-3 (6 lines); hunks: -424,13 +424,13 @@ class TestResponsesRenderedEffort:; symbols: TestResponsesRenderedEffort, render, spy, touching `TestResponsesRenderedEffort, render, spy`; `tensorrt_llm/_torch/models/checkpoints/mistral/tokenizer.py` modified +376/-23 (399 lines); hunks: -1,20 +1,142; -29,9 +151,10 @@ def __init__(self, tokenizer: "TransformersMistralTokenizer"):; symbols: _ImageGridEncoder, __call__, _response_format, _tools, touching `_ImageGridEncoder, __call__, _response_format`; `tensorrt_llm/_torch/models/modeling_mistral.py` modified +181/-52 (233 lines); hunks: -5,6 +5,7; -50,10 +51,10; symbols: get_num_tokens_per_image, to_pil_image, pil_image_size, image_list, touching `get_num_tokens_per_image, to_pil_image, pil_image_size`; `tensorrt_llm/tokenizer/tokenizer.py` modified +83/-1 (84 lines); hunks: -18,14 +18,17; -68,6 +71,35; symbols: TokenizerBase, xgrammar_tokenizer_info, llguidance_tokenizer, __repr__, touching `TokenizerBase, xgrammar_tokenizer_info, llguidance_tokenizer`.
- Code diff details:
  - `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` modified +3/-3 (6 lines); hunks: -424,13 +424,13 @@ class TestResponsesRenderedEffort:; symbols: TestResponsesRenderedEffort, render, spy
  - `tensorrt_llm/_torch/models/checkpoints/mistral/tokenizer.py` modified +376/-23 (399 lines); hunks: -1,20 +1,142; -29,9 +151,10 @@ def __init__(self, tokenizer: "TransformersMistralTokenizer"):; symbols: _ImageGridEncoder, __call__, _response_format, _tools
  - `tensorrt_llm/_torch/models/modeling_mistral.py` modified +181/-52 (233 lines); hunks: -5,6 +5,7; -50,10 +51,10; symbols: get_num_tokens_per_image, to_pil_image, pil_image_size, image_list
  - `tensorrt_llm/tokenizer/tokenizer.py` modified +83/-1 (84 lines); hunks: -18,14 +18,17; -68,6 +71,35; symbols: TokenizerBase, xgrammar_tokenizer_info, llguidance_tokenizer, __repr__
  - `tensorrt_llm/_torch/models/checkpoints/mistral/config_loader.py` modified +5/-4 (9 lines); hunks: -406,10 +406,11 @@ def load(self, checkpoint_dir: str, **kwargs) -> ModelConfig:; symbols: load
- Key code excerpts:

```diff
diff -- tests/unittest/llmapi/apps/test_musespark_serve_extensions.py
@@ -424,13 +424,13 @@ class TestResponsesRenderedEffort:
-        render_conversation = responses_utils.render_conversation
+        render_conversation_with_media = responses_utils.render_conversation_with_media
-            return await render_conversation(*args, **kwargs)
+            return await render_conversation_with_media(*args, **kwargs)
-        monkeypatch.setattr(responses_utils, "render_conversation", spy)
+        monkeypatch.setattr(responses_utils, "render_conversation_with_media", spy)
diff -- tensorrt_llm/_torch/models/checkpoints/mistral/tokenizer.py
@@ -1,20 +1,142 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+import copy
+import hashlib
+from importlib.metadata import version as package_version
-from typing import Union
diff -- tensorrt_llm/_torch/models/modeling_mistral.py
@@ -5,6 +5,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` modified +3/-3
  - runtime: `tensorrt_llm/_torch/models/checkpoints/mistral/tokenizer.py` modified +376/-23; `tensorrt_llm/_torch/models/modeling_mistral.py` modified +181/-52; `tensorrt_llm/tokenizer/tokenizer.py` modified +83/-1; `tensorrt_llm/_torch/models/checkpoints/mistral/config_loader.py` modified +5/-4; `tensorrt_llm/inputs/utils.py` modified +138/-17; `tensorrt_llm/serve/router_utils.py` modified +129/-9
- Risk and verification: The selected diff files include tests in `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22334 - [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22334
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`, `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py`; associated commits `5f937b573483`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +744/-352, 2004 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +3/-26 (29 lines); hunks: -396,35 +396,12 @@ def get_mm_max_tokens_per_item(self, max_num_encoder_token...; symbols: get_mm_max_tokens_per_item, get_preferred_media_io_kwargs, get_dummy_mm_data, touching `get_mm_max_tokens_per_item, get_preferred_media_io_kwargs, get_dummy_mm_data`; `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +1/-14 (15 lines); hunks: -1067,27 +1067,14 @@ def test_the_dummy_batch_fits_the_aggregate_encoder_budg...; symbols: test_the_dummy_batch_fits_the_aggregate_encoder_budget, test_the_model_asks_the_loaders_for_pil, test_the_model_declares_its_own_video_sampling, test_video_sampling_prefs_follow_the_processor_config, touching `test_the_dummy_batch_fits_the_aggregate_encoder_budget, test_the_model_asks_the_loaders_for_pil, test_the_model_declares_its_own_video_sampling`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +3/-26 (29 lines); hunks: -396,35 +396,12 @@ def get_mm_max_tokens_per_item(self, max_num_encoder_token...; symbols: get_mm_max_tokens_per_item, get_preferred_media_io_kwargs, get_dummy_mm_data
  - `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +1/-14 (15 lines); hunks: -1067,27 +1067,14 @@ def test_the_dummy_batch_fits_the_aggregate_encoder_budg...; symbols: test_the_dummy_batch_fits_the_aggregate_encoder_budget, test_the_model_asks_the_loaders_for_pil, test_the_model_declares_its_own_video_sampling, test_video_sampling_prefs_follow_the_processor_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_musespark_open_omni.py
@@ -396,35 +396,12 @@ def get_mm_max_tokens_per_item(self, max_num_encoder_tokens: Optional[int] = Non
-        """Ask the loaders for PIL and for the model's own video sampling.
-        Format: the framework's default is `pt` (`ToTensor()` output, a
-        float32 CHW tensor in 0..1), while this model's preprocessing works on
-        PIL: `to_rgb` composites RGBA by image mode and `resize_lanczos`
-        calls `Image.resize`. Asking for PIL also skips a round-trip through
-        0..1 floats on every request. `_to_pil` still normalizes whatever
diff -- tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py
@@ -1067,27 +1067,14 @@ def test_the_dummy_batch_fits_the_aggregate_encoder_budget():
-def test_the_model_asks_the_loaders_for_pil():
-    """The framework's default is `pt` -- a float32 CHW tensor in 0..1 -- and
-    this preprocessing is written against PIL. Declaring the format is the
-    framework's own mechanism rather than converting on every request."""
-    processor = _build_processor()
-    prefs = processor.get_preferred_media_io_kwargs()
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +3/-26
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +1/-14
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22711 - [#22709][fix] MuseSpark tool parser: scan a whitespace run once in the header patterns

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22711
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/serve/tool_parser/musespark_parser.py`, `tests/unittest/llmapi/apps/test_musespark_tool_parser.py`; associated commits `7aacf4ef35d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +239/-3, 301 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` modified +192/-0 (192 lines); hunks: -16,6 +16,7; -611,6 +612,197 @@ def test_musespark_held_whitespace_is_not_rescanned_per_de...; symbols: test_musespark_held_whitespace_is_not_rescanned_per_delta, _MatchRecorder, __init__, match, touching `test_musespark_held_whitespace_is_not_rescanned_per_delta, _MatchRecorder, __init__`; `tensorrt_llm/serve/tool_parser/musespark_parser.py` modified +47/-3 (50 lines); hunks: -133,9 +133,14 @@ class MuseSparkToolParser(BaseToolParser):; -167,6 +172,10 @@ def __init__(self):; symbols: MuseSparkToolParser, __init__, _reset_streaming_state, _may_hold_header, touching `MuseSparkToolParser, __init__, _reset_streaming_state`.
- Code diff details:
  - `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` modified +192/-0 (192 lines); hunks: -16,6 +16,7; -611,6 +612,197 @@ def test_musespark_held_whitespace_is_not_rescanned_per_de...; symbols: test_musespark_held_whitespace_is_not_rescanned_per_delta, _MatchRecorder, __init__, match
  - `tensorrt_llm/serve/tool_parser/musespark_parser.py` modified +47/-3 (50 lines); hunks: -133,9 +133,14 @@ class MuseSparkToolParser(BaseToolParser):; -167,6 +172,10 @@ def __init__(self):; symbols: MuseSparkToolParser, __init__, _reset_streaming_state, _may_hold_header
- Key code excerpts:

```diff
diff -- tests/unittest/llmapi/apps/test_musespark_tool_parser.py
@@ -16,6 +16,7 @@
+import time
@@ -611,6 +612,197 @@ def test_musespark_held_whitespace_is_not_rescanned_per_delta(monkeypatch, muses
+class _MatchRecorder:
+    """Wraps a compiled pattern and counts its `match` calls."""
+    def __init__(self, pattern):
+        self._pattern, self.calls = pattern, 0
diff -- tensorrt_llm/serve/tool_parser/musespark_parser.py
@@ -133,9 +133,14 @@ class MuseSparkToolParser(BaseToolParser):
-    _HEADER_RE = re.compile(r"(?:<\|start\|>assistant)?(\s+to=(" + _NAME + r"))<\|message\|>")
+    # A header's whitespace begins where a whitespace run begins. A match that
+    # starts inside a run also matches from the start of the run, and trying
+    # every start in a long run takes time quadratic in its length.
+    _HEADER_RE = re.compile(
+        r"(?:<\|start\|>assistant)?(?<!\s)(\s+to=(" + _NAME + r"))<\|message\|>"
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` modified +192/-0
  - runtime: `tensorrt_llm/serve/tool_parser/musespark_parser.py` modified +47/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/llmapi/apps/test_musespark_tool_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22167 - [TRTLLM-17160][test] Run Muse Spark Open's accuracy gate and four-rank MoE tests on GB300

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22167
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/test_musespark_open.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py`, `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py`, `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py`, `tests/unittest/_torch/modeling/test_musespark_open_omni_merge.py` and 6 files; associated commits `06b1cbcd9aee`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +268/-105, 606 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py` modified +95/-57 (152 lines); hunks: -4,24 +4,28; -31,6 +35,7; symbols: test_tower_causality, _golden_files, _checkpoint_dir, _goldens_dir, touching `test_tower_causality, _golden_files, _checkpoint_dir`; `tests/integration/defs/accuracy/test_musespark_open.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: TestMuseSparkOpen, _llm_kwargs, test_nvfp4_4gpus, test_nvfp4_4gpus_sa_spec, touching `TestMuseSparkOpen, _llm_kwargs, test_nvfp4_4gpus`; `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py` modified +51/-21 (72 lines); hunks: -1,13 +1,21; -119,24 +127,24 @@ def reduce(rows):; symbols: reduce, test_tp_forward_distributed_and_graph, _on_every_rank, _tp_forward_on_rank, touching `reduce, test_tp_forward_distributed_and_graph, _on_every_rank`; `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py` modified +11/-16 (27 lines); hunks: -24,9 +24,10; -38,6 +39,7; symbols: is, fails, test_too_many_media_is_an_error, _oracle_dir, touching `is, fails, test_too_many_media_is_an_error`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py` modified +95/-57 (152 lines); hunks: -4,24 +4,28; -31,6 +35,7; symbols: test_tower_causality, _golden_files, _checkpoint_dir, _goldens_dir
  - `tests/integration/defs/accuracy/test_musespark_open.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: TestMuseSparkOpen, _llm_kwargs, test_nvfp4_4gpus, test_nvfp4_4gpus_sa_spec
  - `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py` modified +51/-21 (72 lines); hunks: -1,13 +1,21; -119,24 +127,24 @@ def reduce(rows):; symbols: reduce, test_tp_forward_distributed_and_graph, _on_every_rank, _tp_forward_on_rank
  - `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py` modified +11/-16 (27 lines); hunks: -24,9 +24,10; -38,6 +39,7; symbols: is, fails, test_too_many_media_is_an_error, _oracle_dir
  - `tests/unittest/_torch/modeling/test_musespark_open_omni_merge.py` modified +5/-8 (13 lines); hunks: -33,10 +33,13; -52,16 +55,10; symbols: _oracle_dir
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py
@@ -4,24 +4,28 @@
-contract, the checkpoint-name mirror, and -- when a checkpoint and golden
-files are provided via environment variables -- numeric parity of the tower
-against reference-produced embeddings.
+contract, the checkpoint-name mirror, and numeric parity of the tower
+against reference-produced embeddings, which needs the checkpoint and the
+golden files.
diff -- tests/integration/defs/accuracy/test_musespark_open.py
@@ -0,0 +1,83 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py
@@ -1,13 +1,21 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py` modified +95/-57; `tests/integration/defs/accuracy/test_musespark_open.py` added +83/-0; `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py` modified +51/-21; `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py` modified +11/-16; `tests/unittest/_torch/modeling/test_musespark_open_omni_merge.py` modified +5/-8; `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +5/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py`, `tests/integration/defs/accuracy/test_musespark_open.py`, `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23278 - [https://nvbugs/7185580][fix] Keep default NCCL graphUsageMode in getComm to allow graph/eager mixing

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23278
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`; associated commits `ab0da3a159e1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +33/-26, 116 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +1/-1 (2 lines); hunks: -170,7 +170,7 @@ These options are set within the YAML file passed to `trtllm...; `cpp/tensorrt_llm/common/ncclCommUtils.cpp` modified +0/-1 (1 lines); hunks: -206,7 +206,6 @@ std::shared_ptr getComm(std::set const& group).
- Code diff details:
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +1/-1 (2 lines); hunks: -170,7 +170,7 @@ These options are set within the YAML file passed to `trtllm...
  - `cpp/tensorrt_llm/common/ncclCommUtils.cpp` modified +0/-1 (1 lines); hunks: -206,7 +206,6 @@ std::shared_ptr getComm(std::set const& group)
- Key code excerpts:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md
@@ -170,7 +170,7 @@ These options are set within the YAML file passed to `trtllm-serve` via the `--c
-* **`allreduce_strategy`:** For this model, `AUTO` (the default) is replaced by `NCCL`, `NCCL_SYMMETRIC` is rejected, and any other value is used as given.
+* **`allreduce_strategy`:** For this model, `AUTO` (the default) is replaced by `NCCL`, `NCCL_SYMMETRIC` is rejected, and any other value is used as given. Its NCCL all-reduce run
diff -- cpp/tensorrt_llm/common/ncclCommUtils.cpp
@@ -206,7 +206,6 @@ std::shared_ptr<ncclComm_t> getComm(std::set<int> const& group)
-    config.graphUsageMode = 1;
```

- Extracted files (not manually reviewed):
  - docs: `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +1/-1
  - runtime: `cpp/tensorrt_llm/common/ncclCommUtils.cpp` modified +0/-1
- Risk and verification: Runtime changes concentrate in `cpp/tensorrt_llm/common/ncclCommUtils.cpp`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23239 - [TRTLLM-17165][doc] Muse Spark Open: B200 (SM100) results and limits

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23239
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `tests/integration/defs/accuracy/test_musespark_open.py`; associated commits `2d845d4712a2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +17/-10, 81 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +12/-7 (19 lines); hunks: -7,7 +7,7 @@ SPDX-License-Identifier: Apache-2.0; -17,7 +17,7 @@ The configuration walkthrough focuses on the validated aggrega...; `tests/integration/defs/accuracy/test_musespark_open.py` modified +5/-3 (8 lines); hunks: -14,9 +14,11.
- Code diff details:
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +12/-7 (19 lines); hunks: -7,7 +7,7 @@ SPDX-License-Identifier: Apache-2.0; -17,7 +17,7 @@ The configuration walkthrough focuses on the validated aggrega...
  - `tests/integration/defs/accuracy/test_musespark_open.py` modified +5/-3 (8 lines); hunks: -14,9 +14,11
- Key code excerpts:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md
@@ -7,7 +7,7 @@ SPDX-License-Identifier: Apache-2.0
-This deployment guide provides step-by-step instructions for running the Muse Spark Open (816B-A42B) model using TensorRT LLM on NVIDIA Blackwell GPUs. The deployment configuratio
+This deployment guide provides step-by-step instructions for running the Muse Spark Open (816B-A42B) model using TensorRT LLM on NVIDIA Blackwell GPUs. The deployment configuratio
@@ -17,7 +17,7 @@ The configuration walkthrough focuses on the validated aggregated serving deploy
-* GPU: 4x NVIDIA Blackwell GPUs (`SM100` family) on one node. The configuration in this guide was validated on GB300 NVL GPUs (`SM103`).
+* GPU: 4x NVIDIA Blackwell GPUs (`SM100` family) on one node. The configuration in this guide was validated on GB300 NVL GPUs (`SM103`) and B200 GPUs (`SM100`). B200 has less memo
@@ -31,10 +31,12 @@ The examples below use `/path/to/musespark-open-checkpoint` — replace it with
diff -- tests/integration/defs/accuracy/test_musespark_open.py
@@ -14,9 +14,11 @@
-The recipe is the one in `examples/musespark_open/serve_config.yaml`, with a shorter
-`max_seq_len`, which GSM8K prompts do not need. Thresholds live in
-`references/gsm8k.yaml` under `MODEL_NAME`.
+The tests use the engine settings of `examples/configs/curated/musespark-open.yaml` with
+two changes that GSM8K does not need: a shorter `max_seq_len`, and no guided decoding
+(the recipe sets `guided_decoding_backend: xgrammar`). The eager case also turns off CUDA
```

- Extracted files (not manually reviewed):
  - docs: `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +12/-7
  - tests: `tests/integration/defs/accuracy/test_musespark_open.py` modified +5/-3
- Risk and verification: The selected diff files include tests in `tests/integration/defs/accuracy/test_musespark_open.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22954 - [TRTLLM-18260][feat] Serve the System One and OpenAI Decisions text APIs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22954
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/serve/extensions/musespark.py`; associated commits `c5cb2c5b2ebb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +5774/-29, 6107 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/serve/extensions/musespark.py` modified +4/-0 (4 lines); hunks: -70,6 +70,10 @@ class MuseSparkServingExtension(ServingExtension):; symbols: MuseSparkServingExtension, normalize_reasoning_effort, decision_unavailable_reason, apply_chat_extensions, touching `MuseSparkServingExtension, normalize_reasoning_effort, decision_unavailable_reason`.
- Code diff details:
  - `tensorrt_llm/serve/extensions/musespark.py` modified +4/-0 (4 lines); hunks: -70,6 +70,10 @@ class MuseSparkServingExtension(ServingExtension):; symbols: MuseSparkServingExtension, normalize_reasoning_effort, decision_unavailable_reason, apply_chat_extensions
- Key code excerpts:

```diff
diff -- tensorrt_llm/serve/extensions/musespark.py
@@ -70,6 +70,10 @@ class MuseSparkServingExtension(ServingExtension):
+    def decision_unavailable_reason(self) -> Optional[str]:
+        """Muse Spark always opens a recipient/reasoning header before the answer."""
+        return "Muse Spark emits reasoning and recipient headers before the answer token"
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/serve/extensions/musespark.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/serve/extensions/musespark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23635 - [TRTLLM-18344][test] Add Muse Spark Open two-node stress coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23635
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml`; associated commits `24bc9de94656`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +149/-16, 258 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml` added +86/-0 (86 lines); hunks: -0,0 +1,86.
- Code diff details:
  - `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml` added +86/-0 (86 lines); hunks: -0,0 +1,86
- Key code excerpts:

```diff
diff -- tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml
@@ -0,0 +1,86 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+model: Muse-Spark-Open-816B-A42B-NVFP4
+timeouts:
+  case: 21600
+  cleanup: 600
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml` added +86/-0
- Risk and verification: The selected diff files include tests in `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23544 - [TRTLLM-17994][fix] Muse Spark Open: pass the drafter's inputs through the multimodal wrapper and opt into breakable prefill graphs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23544
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `examples/musespark_open/spec_dflash.yaml`, `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`, `tensorrt_llm/_torch/models/musespark_open_vision.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open_vision.py` and 6 files; associated commits `6ff49592bb16`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +215/-17, 373 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +25/-7 (32 lines); hunks: -1135,8 +1135,17 @@ class MuseSparkForConditionalGeneration(MultimodalModelMi...; -1298,16 +1307,25 @@ def get_language_model_extra_forward_kwargs(; symbols: MuseSparkForConditionalGeneration, get_language_model_extra_forward_kwargs, load_weights, touching `MuseSparkForConditionalGeneration, get_language_model_extra_forward_kwargs, load_weights`; `tensorrt_llm/_torch/models/musespark_open_vision.py` modified +4/-0 (4 lines); hunks: -357,6 +357,10 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +94/-6 (100 lines); hunks: -1340,39 +1340,89 @@ def test_the_merge_hooks_are_the_raw_embedding_and_the_e...; -1391,6 +1441,44 @@ def test_the_mixins_opt_in_features_stay_off():; symbols: test_the_merge_hooks_are_the_raw_embedding_and_the_embed_carrying_ids, test_spec_metadata_and_lora_params_reach_the_decoder, test_speculative_decoding_and_lora_arguments_reach_the_decoder, test_a_media_step_passes_the_prompt_ids_beside_the_merged_embeddings, touching `test_the_merge_hooks_are_the_raw_embedding_and_the_embed_carrying_ids, test_spec_metadata_and_lora_params_reach_the_decoder, test_speculative_decoding_and_lora_arguments_reach_the_decoder`; `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +43/-3 (46 lines); hunks: -196,9 +196,22 @@ speculative_config:; -244,7 +257,7 @@ Compared with the recommended settings above:.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +25/-7 (32 lines); hunks: -1135,8 +1135,17 @@ class MuseSparkForConditionalGeneration(MultimodalModelMi...; -1298,16 +1307,25 @@ def get_language_model_extra_forward_kwargs(; symbols: MuseSparkForConditionalGeneration, get_language_model_extra_forward_kwargs, load_weights
  - `tensorrt_llm/_torch/models/musespark_open_vision.py` modified +4/-0 (4 lines); hunks: -357,6 +357,10 @@ def __init__(; symbols: __init__, forward
  - `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +94/-6 (100 lines); hunks: -1340,39 +1340,89 @@ def test_the_merge_hooks_are_the_raw_embedding_and_the_e...; -1391,6 +1441,44 @@ def test_the_mixins_opt_in_features_stay_off():; symbols: test_the_merge_hooks_are_the_raw_embedding_and_the_embed_carrying_ids, test_spec_metadata_and_lora_params_reach_the_decoder, test_speculative_decoding_and_lora_arguments_reach_the_decoder, test_a_media_step_passes_the_prompt_ids_beside_the_merged_embeddings
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +43/-3 (46 lines); hunks: -196,9 +196,22 @@ speculative_config:; -244,7 +257,7 @@ Compared with the recommended settings above:
  - `tests/unittest/_torch/modeling/test_modeling_musespark_open_vision.py` modified +37/-0 (37 lines); hunks: -22,6 +22,7; -952,3 +953,39 @@ def recording_create(backend_name, *args, **kwargs):; symbols: recording_create, TestLayerRegistry, test_the_breakable_prefill_registry_check_accepts_the_tower
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_musespark_open_omni.py
@@ -1135,8 +1135,17 @@ class MuseSparkForConditionalGeneration(MultimodalModelMixin, PreTrainedModel):
+    Breakable prefill CUDA graphs replay text and media steps through one
+    captured decoder body: the mixin's default
+    `prepare_breakable_cuda_graph_inputs` stages `inputs_embeds`, which is
+    the only per-step body input the decoder reads (no M-RoPE). The towers
+    run outside the graph with their own attention metadata, so their
+    attention layers stay out of the decoder's layer registry.
diff -- tensorrt_llm/_torch/models/musespark_open_vision.py
@@ -357,6 +357,10 @@ def __init__(
+            # The tower runs with its own metadata. A registered layer would
+            # take the custom-op path under torch.compile or a breakable CUDA
+            # graph, which runs it with the decoder's metadata.
+            register_to_config=False,
diff -- tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py
@@ -1340,39 +1340,89 @@ def test_the_merge_hooks_are_the_raw_embedding_and_the_embed_carrying_ids():
-def test_spec_metadata_and_lora_params_reach_the_decoder():
+def test_speculative_decoding_and_lora_arguments_reach_the_decoder():
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +25/-7; `tensorrt_llm/_torch/models/musespark_open_vision.py` modified +4/-0
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +94/-6; `tests/unittest/_torch/modeling/test_modeling_musespark_open_vision.py` modified +37/-0
  - docs: `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +43/-3; `examples/musespark_open/spec_dflash.yaml` modified +6/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open_vision.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
