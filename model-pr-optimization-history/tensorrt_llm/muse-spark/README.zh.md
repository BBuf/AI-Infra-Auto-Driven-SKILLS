# TensorRT-LLM Muse Spark 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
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

## PR 覆盖总览

- Git 时间线核对至 [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8)（2026-12-12）
- git 追溯 PR 数: 20
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 20
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #20643 - [TRTLLM-17144][feat] Load the Muse Spark Open (muse_spark) config

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20643
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/musespark_open.py`, `tests/unittest/_torch/modeling/test_musespark_open_config.py`, `tests/unittest/llmapi/test_musespark_open_tokenizer.py`；关联提交 `3f83defd8c61`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1222/-0，可读 patch 1253 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/configs/musespark_open.py` added +791/-0 (791 lines); hunks: -0,0 +1,791; symbols: MuseSparkOpenVisionConfig, __init__, full_attention_layers, from_hf，涉及 `MuseSparkOpenVisionConfig, __init__, full_attention_layers`；`tests/unittest/llmapi/test_musespark_open_tokenizer.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: fibonacci, checkpoint_dir, tokenizer, test_the_chat_template_comes_from_the_checkpoint_file，涉及 `fibonacci, checkpoint_dir, tokenizer`；`tests/unittest/_torch/modeling/test_musespark_open_config.py` added +278/-0 (278 lines); hunks: -0,0 +1,278; symbols: open_format_config_dict, test_from_open_format_reproduces_flat_config, _only_the_last_layer_is_nope, test_from_open_format_rejects_semantic_changes，涉及 `open_format_config_dict, test_from_open_format_reproduces_flat_config, _only_the_last_layer_is_nope`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/configs/musespark_open.py` added +791/-0 (791 lines); hunks: -0,0 +1,791; symbols: MuseSparkOpenVisionConfig, __init__, full_attention_layers, from_hf
  - `tests/unittest/llmapi/test_musespark_open_tokenizer.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: fibonacci, checkpoint_dir, tokenizer, test_the_chat_template_comes_from_the_checkpoint_file
  - `tests/unittest/_torch/modeling/test_musespark_open_config.py` added +278/-0 (278 lines); hunks: -0,0 +1,278; symbols: open_format_config_dict, test_from_open_format_reproduces_flat_config, _only_the_last_layer_is_nope, test_from_open_format_rejects_semantic_changes
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/configs/musespark_open.py` added +791/-0
  - tests: `tests/unittest/llmapi/test_musespark_open_tokenizer.py` added +143/-0; `tests/unittest/_torch/modeling/test_musespark_open_config.py` added +278/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_musespark_open_tokenizer.py`, `tests/unittest/_torch/modeling/test_musespark_open_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21042 - [TRTLLM-17145][feat] Add the Muse Spark Open model

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21042
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_format.py`, `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_musespark_open.py`, `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`, `tensorrt_llm/_torch/models/musespark_open_audio.py` 等 21 个文件；关联提交 `a0cf14291038`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+13159/-5，可读 patch 13246 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` added +1379/-0 (1379 lines); hunks: -0,0 +1,1379; symbols: directly, MuseSparkInputProcessor, __init__, processor，涉及 `directly, MuseSparkInputProcessor, __init__`；`tensorrt_llm/_torch/models/musespark_open_vision_processing.py` added +1156/-0 (1156 lines); hunks: -0,0 +1,1156; symbols: VisionPreprocessError, MuseSparkOpenPreprocessConfig, token_patch, patch_dim，涉及 `VisionPreprocessError, MuseSparkOpenPreprocessConfig, token_patch`；`tensorrt_llm/_torch/models/modeling_musespark_open.py` added +1002/-0 (1002 lines); hunks: -0,0 +1,1002; symbols: nvtx_layer_ranges_enabled, LayerNvtx, __init__, __call__，涉及 `nvtx_layer_ranges_enabled, LayerNvtx, __init__`；`tensorrt_llm/_torch/models/musespark_open_vision.py` added +986/-0 (986 lines); hunks: -0,0 +1,986; symbols: _gelu_exact, precompute_rope_freqs_cis, apply_rope_2d, _window_geometry，涉及 `_gelu_exact, precompute_rope_freqs_cis, apply_rope_2d`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` added +1379/-0 (1379 lines); hunks: -0,0 +1,1379; symbols: directly, MuseSparkInputProcessor, __init__, processor
  - `tensorrt_llm/_torch/models/musespark_open_vision_processing.py` added +1156/-0 (1156 lines); hunks: -0,0 +1,1156; symbols: VisionPreprocessError, MuseSparkOpenPreprocessConfig, token_patch, patch_dim
  - `tensorrt_llm/_torch/models/modeling_musespark_open.py` added +1002/-0 (1002 lines); hunks: -0,0 +1,1002; symbols: nvtx_layer_ranges_enabled, LayerNvtx, __init__, __call__
  - `tensorrt_llm/_torch/models/musespark_open_vision.py` added +986/-0 (986 lines); hunks: -0,0 +1,986; symbols: _gelu_exact, precompute_rope_freqs_cis, apply_rope_2d, _window_geometry
  - `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_weight_mapper.py` added +871/-0 (871 lines); hunks: -0,0 +1,871; symbols: WeightAccounting, __init__, ignored_perception, summary
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` added +1379/-0; `tensorrt_llm/_torch/models/musespark_open_vision_processing.py` added +1156/-0; `tensorrt_llm/_torch/models/modeling_musespark_open.py` added +1002/-0; `tensorrt_llm/_torch/models/musespark_open_vision.py` added +986/-0; `tensorrt_llm/_torch/models/checkpoints/hf/musespark_open_weight_mapper.py` added +871/-0; `tensorrt_llm/_torch/models/musespark_open_audio.py` added +427/-0
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` added +1666/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21356 - [TRTLLM-17146][feat] Add the Muse Spark Open decoder fast paths

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21356
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_musespark_open.py`, `tensorrt_llm/_torch/models/musespark_open_boundary.py`, `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py`, `tensorrt_llm/_torch/models/musespark_open_kernels.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open.py` 等 19 个文件；关联提交 `36ef46d2530d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+5364/-57，可读 patch 5662 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py` added +989/-0 (989 lines); hunks: -0,0 +1,989; symbols: _dsl_version_supported, _pdl_enabled, _asm, _u32，涉及 `_dsl_version_supported, _pdl_enabled, _asm`；`tensorrt_llm/_torch/models/musespark_open_kernels.py` added +598/-0 (598 lines); hunks: -0,0 +1,598; symbols: _post_expert_norm_combine_kernel, post_expert_norm_combine_supported, post_expert_norm_combine, _gated_residual_after_rmsnorm_kernel，涉及 `_post_expert_norm_combine_kernel, post_expert_norm_combine_supported, post_expert_norm_combine`；`tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +409/-43 (452 lines); hunks: -26,19 +26,29; -49,17 +59,23; symbols: post_expert_norm_combine, _routing_weights, requires_separated_routing, apply，涉及 `post_expert_norm_combine, _routing_weights, requires_separated_routing`；`tensorrt_llm/_torch/models/musespark_open_boundary.py` added +340/-0 (340 lines); hunks: -0,0 +1,340; symbols: _float_bits, _ClusterBoundaryKernel, __init__, __call__，涉及 `_float_bits, _ClusterBoundaryKernel, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py` added +989/-0 (989 lines); hunks: -0,0 +1,989; symbols: _dsl_version_supported, _pdl_enabled, _asm, _u32
  - `tensorrt_llm/_torch/models/musespark_open_kernels.py` added +598/-0 (598 lines); hunks: -0,0 +1,598; symbols: _post_expert_norm_combine_kernel, post_expert_norm_combine_supported, post_expert_norm_combine, _gated_residual_after_rmsnorm_kernel
  - `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +409/-43 (452 lines); hunks: -26,19 +26,29; -49,17 +59,23; symbols: post_expert_norm_combine, _routing_weights, requires_separated_routing, apply
  - `tensorrt_llm/_torch/models/musespark_open_boundary.py` added +340/-0 (340 lines); hunks: -0,0 +1,340; symbols: _float_bits, _ClusterBoundaryKernel, __init__, __call__
  - `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` added +423/-0 (423 lines); hunks: -0,0 +1,423; symbols: _run_rank, _on_every_rank, _check_call, _all_ranks
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/musespark_open_finalize_ar.py` added +989/-0; `tensorrt_llm/_torch/models/musespark_open_kernels.py` added +598/-0; `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +409/-43; `tensorrt_llm/_torch/models/musespark_open_boundary.py` added +340/-0
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` added +423/-0; `tests/unittest/_torch/modeling/test_musespark_open_finalize_allreduce.py` added +384/-0; `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py` added +330/-0; `tests/unittest/_torch/modeling/test_musespark_open_boundary_fusion.py` added +287/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py`, `tests/unittest/_torch/modeling/test_musespark_open_finalize_allreduce.py`, `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py`, `tests/unittest/_torch/modeling/test_musespark_open_boundary_fusion.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21049 - [TRTLLM-17136][feat] Serve Muse Spark Open: reasoning and tool parsers, effort scale, native tools

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21049
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/llmapi/reasoning/musespark.py`, `tensorrt_llm/serve/extensions/musespark.py`, `tensorrt_llm/serve/tool_parser/musespark_parser.py`, `tests/unittest/llmapi/apps/test_musespark_chat_template.py`, `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` 等 7 个文件；关联提交 `2e652e9280dd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+3952/-68，可读 patch 4439 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` added +746/-0 (746 lines); hunks: -0,0 +1,746; symbols: musespark_block, musespark_invoke, musespark_sample_tools, musespark_parser，涉及 `musespark_block, musespark_invoke, musespark_sample_tools`；`tensorrt_llm/serve/tool_parser/musespark_parser.py` added +617/-0 (617 lines); hunks: -0,0 +1,617; symbols: _declared_schema, _admits_null, _parse_param_value, MuseSparkToolParser，涉及 `_declared_schema, _admits_null, _parse_param_value`；`tests/unittest/llmapi/test_musespark_reasoning_parser.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: musespark_make_parser, musespark_stream_chunks, test_musespark_parse, test_musespark_parse_resets_state，涉及 `musespark_make_parser, musespark_stream_chunks, test_musespark_parse`；`tensorrt_llm/llmapi/reasoning/musespark.py` added +401/-0 (401 lines); hunks: -0,0 +1,401; symbols: MuseSparkReasoningParser, __init__, _reset, _partial_suffix_len，涉及 `MuseSparkReasoningParser, __init__, _reset`。
- 代码 diff 细节:
  - `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` added +746/-0 (746 lines); hunks: -0,0 +1,746; symbols: musespark_block, musespark_invoke, musespark_sample_tools, musespark_parser
  - `tensorrt_llm/serve/tool_parser/musespark_parser.py` added +617/-0 (617 lines); hunks: -0,0 +1,617; symbols: _declared_schema, _admits_null, _parse_param_value, MuseSparkToolParser
  - `tests/unittest/llmapi/test_musespark_reasoning_parser.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: musespark_make_parser, musespark_stream_chunks, test_musespark_parse, test_musespark_parse_resets_state
  - `tensorrt_llm/llmapi/reasoning/musespark.py` added +401/-0 (401 lines); hunks: -0,0 +1,401; symbols: MuseSparkReasoningParser, __init__, _reset, _partial_suffix_len
  - `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` added +524/-0 (524 lines); hunks: -0,0 +1,524; symbols: make_request, TestReasoningEffortSchema, test_all_supported_efforts_accepted, test_unknown_effort_rejected
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` added +746/-0; `tests/unittest/llmapi/test_musespark_reasoning_parser.py` added +505/-0; `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` added +524/-0; `tests/unittest/llmapi/apps/test_musespark_chat_template.py` added +208/-0
  - runtime: `tensorrt_llm/serve/tool_parser/musespark_parser.py` added +617/-0; `tensorrt_llm/llmapi/reasoning/musespark.py` added +401/-0; `tensorrt_llm/serve/extensions/musespark.py` added +120/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/apps/test_musespark_tool_parser.py`, `tests/unittest/llmapi/test_musespark_reasoning_parser.py`, `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py`, `tests/unittest/llmapi/apps/test_musespark_chat_template.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21778 - [TRTLLM-14954][feat] Add MoeConfig.tactic to pin a MoE implementation by its id

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21778
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_musespark_open.py`, `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py`；关联提交 `ef83ce246944`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 67 个文件，+6951/-1349，可读 patch 10831 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +57/-20 (77 lines); hunks: -37,7 +37,6; -608,6 +607,50 @@ def forward(; symbols: forward, _is_quant_excluded_layer, _quant_excluded_layer_moe_backend, _warn_tactic_skips_quant_excluded_layers，涉及 `forward, _is_quant_excluded_layer, _quant_excluded_layer_moe_backend`；`tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py` modified +95/-4 (99 lines); hunks: -6,7 +6,8; -15,6 +16,7; symbols: _scheduler, test_the_moe_registers_its_finalize_when_it_creates_the_experts, _capture_create_moe, create_moe，涉及 `_scheduler, test_the_moe_registers_its_finalize_when_it_creates_the_experts, _capture_create_moe`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +57/-20 (77 lines); hunks: -37,7 +37,6; -608,6 +607,50 @@ def forward(; symbols: forward, _is_quant_excluded_layer, _quant_excluded_layer_moe_backend, _warn_tactic_skips_quant_excluded_layers
  - `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py` modified +95/-4 (99 lines); hunks: -6,7 +6,8; -15,6 +16,7; symbols: _scheduler, test_the_moe_registers_its_finalize_when_it_creates_the_experts, _capture_create_moe, create_moe
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open.py` modified +57/-20
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py` modified +95/-4
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_musespark_open_moe_finalize_hook.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22055 - [None][fix] Stabilize MPI startup, readiness and CI tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22055
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py`；关联提交 `8abdc291c375`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+1786/-1211，可读 patch 3825 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py` modified +13/-23 (36 lines); hunks: -1,6 +1,18; -10,9 +22,6; symbols: test_modules_import_without_cute_dsl, recorded，涉及 `test_modules_import_without_cute_dsl, recorded`；`tensorrt_llm/serve/disagg_coordinator.py` modified +48/-13 (61 lines); hunks: -83,6 +83,7; -547,6 +548,8 @@ def __init__(; symbols: coordinator_reservation_timeout, __init__, session, start，涉及 `coordinator_reservation_timeout, __init__, session`；`cpp/tensorrt_llm/runtime/utils/mpiUtils.cpp` modified +18/-2 (20 lines); hunks: -24,6 +24,7; -96,7 +97,7 @@ MPI_Op getMpiOp(MpiOp op)。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py` modified +13/-23 (36 lines); hunks: -1,6 +1,18; -10,9 +22,6; symbols: test_modules_import_without_cute_dsl, recorded
  - `tensorrt_llm/serve/disagg_coordinator.py` modified +48/-13 (61 lines); hunks: -83,6 +83,7; -547,6 +548,8 @@ def __init__(; symbols: coordinator_reservation_timeout, __init__, session, start
  - `cpp/tensorrt_llm/runtime/utils/mpiUtils.cpp` modified +18/-2 (20 lines); hunks: -24,6 +24,7; -96,7 +97,7 @@ MPI_Op getMpiOp(MpiOp op)
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py` modified +13/-23
  - runtime: `tensorrt_llm/serve/disagg_coordinator.py` modified +48/-13; `cpp/tensorrt_llm/runtime/utils/mpiUtils.cpp` modified +18/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_musespark_open_finalize_local.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20802 - [None][feat] Let users choose the attention backend for each multimodal encoder

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20802
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`；关联提交 `ed33911e7de4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+1097/-14，可读 patch 1633 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +4/-0 (4 lines); hunks: -1160,6 +1160,10 @@ class MuseSparkForConditionalGeneration(MultimodalModelMi...; symbols: MuseSparkForConditionalGeneration，涉及 `MuseSparkForConditionalGeneration`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +4/-0 (4 lines); hunks: -1160,6 +1160,10 @@ class MuseSparkForConditionalGeneration(MultimodalModelMi...; symbols: MuseSparkForConditionalGeneration
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_musespark_open_omni.py
@@ -1160,6 +1160,10 @@ class MuseSparkForConditionalGeneration(MultimodalModelMixin, PreTrainedModel):
+    # The vision tower derives its backend from the decoder's, and the audio
+    # tower is plain PyTorch; neither applies encoder overrides.
+    supported_encoder_attention_backends = {"vision": frozenset(), "audio": frozenset()}
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22226 - [None][test] Enable additional Pyrefly diagnostics for tests and fix reported errors

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22226
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py`, `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py`, `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py`；关联提交 `e80e20de35fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 111 个文件，+858/-1097，可读 patch 3389 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py` modified +12/-3 (15 lines); hunks: -128,7 +128,10 @@ def _random_sequences(rank, mapping):; -180,7 +183,10 @@ def _delayed_ranks(rank, mapping, pattern):; symbols: _random_sequences, _delayed_ranks, _two_workspaces，涉及 `_random_sequences, _delayed_ranks, _two_workspaces`；`tests/unittest/_torch/modeling/test_musespark_open_full_routing.py` modified +7/-1 (8 lines); hunks: -173,7 +173,13 @@ def test_sorted_routing_matches_an_argmax_reference_on_muta...; symbols: test_sorted_routing_matches_an_argmax_reference_on_mutable_inputs，涉及 `test_sorted_routing_matches_an_argmax_reference_on_mutable_inputs`；`tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` modified +2/-2 (4 lines); hunks: -402,14 +402,14 @@ def _drop_after_enqueue(rank, mapping):; symbols: _drop_after_enqueue，涉及 `_drop_after_enqueue`；`tensorrt_llm/inputs/registry.py` modified +11/-5 (16 lines); hunks: -22,9 +22,8; -1462,13 +1461,20 @@ def maybe_compute_mm_embed_cumsum(; symbols: maybe_compute_mm_embed_cumsum, _InputProcessorCallable, __call__, create_input_processor_with_hash，涉及 `maybe_compute_mm_embed_cumsum, _InputProcessorCallable, __call__`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py` modified +12/-3 (15 lines); hunks: -128,7 +128,10 @@ def _random_sequences(rank, mapping):; -180,7 +183,10 @@ def _delayed_ranks(rank, mapping, pattern):; symbols: _random_sequences, _delayed_ranks, _two_workspaces
  - `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py` modified +7/-1 (8 lines); hunks: -173,7 +173,13 @@ def test_sorted_routing_matches_an_argmax_reference_on_muta...; symbols: test_sorted_routing_matches_an_argmax_reference_on_mutable_inputs
  - `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` modified +2/-2 (4 lines); hunks: -402,14 +402,14 @@ def _drop_after_enqueue(rank, mapping):; symbols: _drop_after_enqueue
  - `tensorrt_llm/inputs/registry.py` modified +11/-5 (16 lines); hunks: -22,9 +22,8; -1462,13 +1461,20 @@ def maybe_compute_mm_embed_cumsum(; symbols: maybe_compute_mm_embed_cumsum, _InputProcessorCallable, __call__, create_input_processor_with_hash
  - `tensorrt_llm/_torch/pyexecutor/sampler/__init__.py` modified +7/-0 (7 lines); hunks: -61,6 +61,13
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py` modified +12/-3; `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py` modified +7/-1; `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py` modified +2/-2
  - runtime: `tensorrt_llm/inputs/registry.py` modified +11/-5; `tensorrt_llm/_torch/pyexecutor/sampler/__init__.py` modified +7/-0; `tensorrt_llm/runtime/kv_cache_manager_v2/__init__.pyi` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_musespark_open_finalize_stress.py`, `tests/unittest/_torch/modeling/test_musespark_open_full_routing.py`, `tests/unittest/_torch/modeling/test_musespark_open_finalize_lifecycle.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20711 - [TRTLLM-16725][refactor] BREAKING: Simplify ModelLoader.load() and move its helpers to models/checkpoints

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20711
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_musespark_open.py`；关联提交 `2978f8c57ed4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 32 个文件，+3115/-2572，可读 patch 7736 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_musespark_open.py` modified +4/-4 (8 lines); hunks: -241,12 +241,12 @@ def __init__(self):; symbols: __init__, test_frozen_constant_cache_fills_from_either_loader_walk，涉及 `__init__, test_frozen_constant_cache_fills_from_either_loader_walk`；`tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py` added +624/-0 (624 lines); hunks: -0,0 +1,624; symbols: _with_fp8_block_scale_weights, name, get_speculative_mode_name, get_post_transform_transfer_scope，涉及 `_with_fp8_block_scale_weights, name, get_speculative_mode_name`；`tensorrt_llm/_torch/models/checkpoints/gms/model_loading.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: GmsLoadResult, load_gms_weights, _load_gms_writer_weights, _load_gms_writer_draft_weights，涉及 `GmsLoadResult, load_gms_weights, _load_gms_writer_weights`；`tensorrt_llm/_torch/models/checkpoints/memory_init.py` added +247/-0 (247 lines); hunks: -0,0 +1,247; symbols: create_model_with_meta_tensors, allocate_model_on_cuda, init_meta_tensors_on_cuda, _init_meta_tensor_on_cuda，涉及 `create_model_with_meta_tensors, allocate_model_on_cuda, init_meta_tensors_on_cuda`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_musespark_open.py` modified +4/-4 (8 lines); hunks: -241,12 +241,12 @@ def __init__(self):; symbols: __init__, test_frozen_constant_cache_fills_from_either_loader_walk
  - `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py` added +624/-0 (624 lines); hunks: -0,0 +1,624; symbols: _with_fp8_block_scale_weights, name, get_speculative_mode_name, get_post_transform_transfer_scope
  - `tensorrt_llm/_torch/models/checkpoints/gms/model_loading.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: GmsLoadResult, load_gms_weights, _load_gms_writer_weights, _load_gms_writer_draft_weights
  - `tensorrt_llm/_torch/models/checkpoints/memory_init.py` added +247/-0 (247 lines); hunks: -0,0 +1,247; symbols: create_model_with_meta_tensors, allocate_model_on_cuda, init_meta_tensors_on_cuda, _init_meta_tensor_on_cuda
  - `tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py` modified +144/-89 (233 lines); hunks: -103,6 +103,14 @@ class _CheckpointIOStatus:; -177,6 +185,28 @@ def checkpoint_io_policy(self) -> CheckpointIOPolicy:; symbols: _CheckpointIOStatus, checkpoint_io_policy, last_checkpoint_io_status, record_session_timings
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_musespark_open.py` modified +4/-4
  - runtime: `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py` added +624/-0; `tensorrt_llm/_torch/models/checkpoints/gms/model_loading.py` added +485/-0; `tensorrt_llm/_torch/models/checkpoints/memory_init.py` added +247/-0; `tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py` modified +144/-89; `tensorrt_llm/_torch/models/checkpoints/model_hooks.py` added +109/-0; `tensorrt_llm/_torch/models/checkpoints/hf/checkpoint_loader.py` modified +39/-26
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_musespark_open.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22166 - [TRTLLM-17166][doc] Add the Muse Spark Open deployment guides and examples

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22166
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `docs/source/deployment-guide/deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md`, `examples/configs/curated/musespark-open.yaml`, `examples/musespark_open/README.md`, `examples/musespark_open/spec_dflash.yaml`；关联提交 `39f06858fe3b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+620/-2，可读 patch 683 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/configs/curated/musespark-open.yaml` added +31/-0 (31 lines); hunks: -0,0 +1,31；`docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` added +317/-0 (317 lines); hunks: -0,0 +1,317；`examples/musespark_open/README.md` added +117/-0 (117 lines); hunks: -0,0 +1,117；`docs/source/deployment-guide/deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md` added +57/-0 (57 lines); hunks: -0,0 +1,57。
- 代码 diff 细节:
  - `examples/configs/curated/musespark-open.yaml` added +31/-0 (31 lines); hunks: -0,0 +1,31
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` added +317/-0 (317 lines); hunks: -0,0 +1,317
  - `examples/musespark_open/README.md` added +117/-0 (117 lines); hunks: -0,0 +1,117
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md` added +57/-0 (57 lines); hunks: -0,0 +1,57
  - `examples/musespark_open/spec_dflash.yaml` added +17/-0 (17 lines); hunks: -0,0 +1,17
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `examples/configs/curated/musespark-open.yaml` added +31/-0; `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` added +317/-0; `examples/musespark_open/README.md` added +117/-0; `docs/source/deployment-guide/deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md` added +57/-0; `examples/musespark_open/spec_dflash.yaml` added +17/-0
- 验证与风险: 该 PR 主要落在文档/示例 `examples/configs/curated/musespark-open.yaml`, `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `examples/musespark_open/README.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #22498 - [TRTLLM-17991][doc] Muse Spark Open: agentic (AgentX) serving recipes for GB300

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22498
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `examples/configs/curated/musespark-open-agentic-balanced.yaml`, `examples/configs/curated/musespark-open-agentic-max-throughput.yaml`, `examples/configs/curated/musespark-open.yaml`, `examples/musespark_open/README.md`；关联提交 `c5fab589a249`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+242/-7，可读 patch 299 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/configs/curated/musespark-open-agentic-max-throughput.yaml` added +62/-0 (62 lines); hunks: -0,0 +1,62；`examples/configs/curated/musespark-open-agentic-balanced.yaml` added +61/-0 (61 lines); hunks: -0,0 +1,61；`examples/configs/curated/musespark-open.yaml` modified +0/-6 (6 lines); hunks: -7,14 +7,10; -26,6 +22,4 @@ kv_cache_config:；`docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +93/-1 (94 lines); hunks: -40,6 +40,7 @@ The examples below use `/path/to/musespark-open-checkpoint` —...; -74,7 +75,7 @@ If you want to use latest main branch, you can choose to build...。
- 代码 diff 细节:
  - `examples/configs/curated/musespark-open-agentic-max-throughput.yaml` added +62/-0 (62 lines); hunks: -0,0 +1,62
  - `examples/configs/curated/musespark-open-agentic-balanced.yaml` added +61/-0 (61 lines); hunks: -0,0 +1,61
  - `examples/configs/curated/musespark-open.yaml` modified +0/-6 (6 lines); hunks: -7,14 +7,10; -26,6 +22,4 @@ kv_cache_config:
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +93/-1 (94 lines); hunks: -40,6 +40,7 @@ The examples below use `/path/to/musespark-open-checkpoint` —...; -74,7 +75,7 @@ If you want to use latest main branch, you can choose to build...
  - `examples/musespark_open/README.md` modified +14/-0 (14 lines); hunks: -99,6 +99,20 @@ Model-free suffix-automaton (SA) drafting is also available;...
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `examples/configs/curated/musespark-open-agentic-max-throughput.yaml` added +62/-0; `examples/configs/curated/musespark-open-agentic-balanced.yaml` added +61/-0; `examples/configs/curated/musespark-open.yaml` modified +0/-6; `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +93/-1; `examples/musespark_open/README.md` modified +14/-0
- 验证与风险: 该 PR 主要落在文档/示例 `examples/configs/curated/musespark-open-agentic-max-throughput.yaml`, `examples/configs/curated/musespark-open-agentic-balanced.yaml`, `examples/configs/curated/musespark-open.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #22185 - [None][feat] Mistral-native serving: Tekken tokenizer fixes, guided decoding and mistral-common rendering

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22185
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py`；关联提交 `4afab34153f2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+4076/-277，可读 patch 5685 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` modified +3/-3 (6 lines); hunks: -424,13 +424,13 @@ class TestResponsesRenderedEffort:; symbols: TestResponsesRenderedEffort, render, spy，涉及 `TestResponsesRenderedEffort, render, spy`；`tensorrt_llm/_torch/models/checkpoints/mistral/tokenizer.py` modified +376/-23 (399 lines); hunks: -1,20 +1,142; -29,9 +151,10 @@ def __init__(self, tokenizer: "TransformersMistralTokenizer"):; symbols: _ImageGridEncoder, __call__, _response_format, _tools，涉及 `_ImageGridEncoder, __call__, _response_format`；`tensorrt_llm/_torch/models/modeling_mistral.py` modified +181/-52 (233 lines); hunks: -5,6 +5,7; -50,10 +51,10; symbols: get_num_tokens_per_image, to_pil_image, pil_image_size, image_list，涉及 `get_num_tokens_per_image, to_pil_image, pil_image_size`；`tensorrt_llm/tokenizer/tokenizer.py` modified +83/-1 (84 lines); hunks: -18,14 +18,17; -68,6 +71,35; symbols: TokenizerBase, xgrammar_tokenizer_info, llguidance_tokenizer, __repr__，涉及 `TokenizerBase, xgrammar_tokenizer_info, llguidance_tokenizer`。
- 代码 diff 细节:
  - `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` modified +3/-3 (6 lines); hunks: -424,13 +424,13 @@ class TestResponsesRenderedEffort:; symbols: TestResponsesRenderedEffort, render, spy
  - `tensorrt_llm/_torch/models/checkpoints/mistral/tokenizer.py` modified +376/-23 (399 lines); hunks: -1,20 +1,142; -29,9 +151,10 @@ def __init__(self, tokenizer: "TransformersMistralTokenizer"):; symbols: _ImageGridEncoder, __call__, _response_format, _tools
  - `tensorrt_llm/_torch/models/modeling_mistral.py` modified +181/-52 (233 lines); hunks: -5,6 +5,7; -50,10 +51,10; symbols: get_num_tokens_per_image, to_pil_image, pil_image_size, image_list
  - `tensorrt_llm/tokenizer/tokenizer.py` modified +83/-1 (84 lines); hunks: -18,14 +18,17; -68,6 +71,35; symbols: TokenizerBase, xgrammar_tokenizer_info, llguidance_tokenizer, __repr__
  - `tensorrt_llm/_torch/models/checkpoints/mistral/config_loader.py` modified +5/-4 (9 lines); hunks: -406,10 +406,11 @@ def load(self, checkpoint_dir: str, **kwargs) -> ModelConfig:; symbols: load
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py` modified +3/-3
  - runtime: `tensorrt_llm/_torch/models/checkpoints/mistral/tokenizer.py` modified +376/-23; `tensorrt_llm/_torch/models/modeling_mistral.py` modified +181/-52; `tensorrt_llm/tokenizer/tokenizer.py` modified +83/-1; `tensorrt_llm/_torch/models/checkpoints/mistral/config_loader.py` modified +5/-4; `tensorrt_llm/inputs/utils.py` modified +138/-17; `tensorrt_llm/serve/router_utils.py` modified +129/-9
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/apps/test_musespark_serve_extensions.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22334 - [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22334
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`, `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py`；关联提交 `5f937b573483`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+744/-352，可读 patch 2004 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +3/-26 (29 lines); hunks: -396,35 +396,12 @@ def get_mm_max_tokens_per_item(self, max_num_encoder_token...; symbols: get_mm_max_tokens_per_item, get_preferred_media_io_kwargs, get_dummy_mm_data，涉及 `get_mm_max_tokens_per_item, get_preferred_media_io_kwargs, get_dummy_mm_data`；`tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +1/-14 (15 lines); hunks: -1067,27 +1067,14 @@ def test_the_dummy_batch_fits_the_aggregate_encoder_budg...; symbols: test_the_dummy_batch_fits_the_aggregate_encoder_budget, test_the_model_asks_the_loaders_for_pil, test_the_model_declares_its_own_video_sampling, test_video_sampling_prefs_follow_the_processor_config，涉及 `test_the_dummy_batch_fits_the_aggregate_encoder_budget, test_the_model_asks_the_loaders_for_pil, test_the_model_declares_its_own_video_sampling`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +3/-26 (29 lines); hunks: -396,35 +396,12 @@ def get_mm_max_tokens_per_item(self, max_num_encoder_token...; symbols: get_mm_max_tokens_per_item, get_preferred_media_io_kwargs, get_dummy_mm_data
  - `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +1/-14 (15 lines); hunks: -1067,27 +1067,14 @@ def test_the_dummy_batch_fits_the_aggregate_encoder_budg...; symbols: test_the_dummy_batch_fits_the_aggregate_encoder_budget, test_the_model_asks_the_loaders_for_pil, test_the_model_declares_its_own_video_sampling, test_video_sampling_prefs_follow_the_processor_config
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +3/-26
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +1/-14
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22711 - [#22709][fix] MuseSpark tool parser: scan a whitespace run once in the header patterns

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22711
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/tool_parser/musespark_parser.py`, `tests/unittest/llmapi/apps/test_musespark_tool_parser.py`；关联提交 `7aacf4ef35d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+239/-3，可读 patch 301 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` modified +192/-0 (192 lines); hunks: -16,6 +16,7; -611,6 +612,197 @@ def test_musespark_held_whitespace_is_not_rescanned_per_de...; symbols: test_musespark_held_whitespace_is_not_rescanned_per_delta, _MatchRecorder, __init__, match，涉及 `test_musespark_held_whitespace_is_not_rescanned_per_delta, _MatchRecorder, __init__`；`tensorrt_llm/serve/tool_parser/musespark_parser.py` modified +47/-3 (50 lines); hunks: -133,9 +133,14 @@ class MuseSparkToolParser(BaseToolParser):; -167,6 +172,10 @@ def __init__(self):; symbols: MuseSparkToolParser, __init__, _reset_streaming_state, _may_hold_header，涉及 `MuseSparkToolParser, __init__, _reset_streaming_state`。
- 代码 diff 细节:
  - `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` modified +192/-0 (192 lines); hunks: -16,6 +16,7; -611,6 +612,197 @@ def test_musespark_held_whitespace_is_not_rescanned_per_de...; symbols: test_musespark_held_whitespace_is_not_rescanned_per_delta, _MatchRecorder, __init__, match
  - `tensorrt_llm/serve/tool_parser/musespark_parser.py` modified +47/-3 (50 lines); hunks: -133,9 +133,14 @@ class MuseSparkToolParser(BaseToolParser):; -167,6 +172,10 @@ def __init__(self):; symbols: MuseSparkToolParser, __init__, _reset_streaming_state, _may_hold_header
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/apps/test_musespark_tool_parser.py` modified +192/-0
  - runtime: `tensorrt_llm/serve/tool_parser/musespark_parser.py` modified +47/-3
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/apps/test_musespark_tool_parser.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22167 - [TRTLLM-17160][test] Run Muse Spark Open's accuracy gate and four-rank MoE tests on GB300

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22167
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/accuracy/test_musespark_open.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py`, `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py`, `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py`, `tests/unittest/_torch/modeling/test_musespark_open_omni_merge.py` 等 6 个文件；关联提交 `06b1cbcd9aee`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+268/-105，可读 patch 606 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py` modified +95/-57 (152 lines); hunks: -4,24 +4,28; -31,6 +35,7; symbols: test_tower_causality, _golden_files, _checkpoint_dir, _goldens_dir，涉及 `test_tower_causality, _golden_files, _checkpoint_dir`；`tests/integration/defs/accuracy/test_musespark_open.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: TestMuseSparkOpen, _llm_kwargs, test_nvfp4_4gpus, test_nvfp4_4gpus_sa_spec，涉及 `TestMuseSparkOpen, _llm_kwargs, test_nvfp4_4gpus`；`tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py` modified +51/-21 (72 lines); hunks: -1,13 +1,21; -119,24 +127,24 @@ def reduce(rows):; symbols: reduce, test_tp_forward_distributed_and_graph, _on_every_rank, _tp_forward_on_rank，涉及 `reduce, test_tp_forward_distributed_and_graph, _on_every_rank`；`tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py` modified +11/-16 (27 lines); hunks: -24,9 +24,10; -38,6 +39,7; symbols: is, fails, test_too_many_media_is_an_error, _oracle_dir，涉及 `is, fails, test_too_many_media_is_an_error`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py` modified +95/-57 (152 lines); hunks: -4,24 +4,28; -31,6 +35,7; symbols: test_tower_causality, _golden_files, _checkpoint_dir, _goldens_dir
  - `tests/integration/defs/accuracy/test_musespark_open.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: TestMuseSparkOpen, _llm_kwargs, test_nvfp4_4gpus, test_nvfp4_4gpus_sa_spec
  - `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py` modified +51/-21 (72 lines); hunks: -1,13 +1,21; -119,24 +127,24 @@ def reduce(rows):; symbols: reduce, test_tp_forward_distributed_and_graph, _on_every_rank, _tp_forward_on_rank
  - `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py` modified +11/-16 (27 lines); hunks: -24,9 +24,10; -38,6 +39,7; symbols: is, fails, test_too_many_media_is_an_error, _oracle_dir
  - `tests/unittest/_torch/modeling/test_musespark_open_omni_merge.py` modified +5/-8 (13 lines); hunks: -33,10 +33,13; -52,16 +55,10; symbols: _oracle_dir
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py` modified +95/-57; `tests/integration/defs/accuracy/test_musespark_open.py` added +83/-0; `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py` modified +51/-21; `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py` modified +11/-16; `tests/unittest/_torch/modeling/test_musespark_open_omni_merge.py` modified +5/-8; `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +5/-3
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_musespark_open_omni_audio.py`, `tests/integration/defs/accuracy/test_musespark_open.py`, `tests/unittest/_torch/modeling/test_musespark_open_moe_tp.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open_preprocess.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23278 - [https://nvbugs/7185580][fix] Keep default NCCL graphUsageMode in getComm to allow graph/eager mixing

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23278
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`；关联提交 `ab0da3a159e1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+33/-26，可读 patch 116 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +1/-1 (2 lines); hunks: -170,7 +170,7 @@ These options are set within the YAML file passed to `trtllm...；`cpp/tensorrt_llm/common/ncclCommUtils.cpp` modified +0/-1 (1 lines); hunks: -206,7 +206,6 @@ std::shared_ptr getComm(std::set const& group)。
- 代码 diff 细节:
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +1/-1 (2 lines); hunks: -170,7 +170,7 @@ These options are set within the YAML file passed to `trtllm...
  - `cpp/tensorrt_llm/common/ncclCommUtils.cpp` modified +0/-1 (1 lines); hunks: -206,7 +206,6 @@ std::shared_ptr getComm(std::set const& group)
- 关键代码摘录:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md
@@ -170,7 +170,7 @@ These options are set within the YAML file passed to `trtllm-serve` via the `--c
-* **`allreduce_strategy`:** For this model, `AUTO` (the default) is replaced by `NCCL`, `NCCL_SYMMETRIC` is rejected, and any other value is used as given.
+* **`allreduce_strategy`:** For this model, `AUTO` (the default) is replaced by `NCCL`, `NCCL_SYMMETRIC` is rejected, and any other value is used as given. Its NCCL all-reduce run
diff -- cpp/tensorrt_llm/common/ncclCommUtils.cpp
@@ -206,7 +206,6 @@ std::shared_ptr<ncclComm_t> getComm(std::set<int> const& group)
-    config.graphUsageMode = 1;
```

- 提取文件（未人工审阅）:
  - docs: `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +1/-1
  - runtime: `cpp/tensorrt_llm/common/ncclCommUtils.cpp` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `cpp/tensorrt_llm/common/ncclCommUtils.cpp`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23239 - [TRTLLM-17165][doc] Muse Spark Open: B200 (SM100) results and limits

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23239
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `tests/integration/defs/accuracy/test_musespark_open.py`；关联提交 `2d845d4712a2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+17/-10，可读 patch 81 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +12/-7 (19 lines); hunks: -7,7 +7,7 @@ SPDX-License-Identifier: Apache-2.0; -17,7 +17,7 @@ The configuration walkthrough focuses on the validated aggrega...；`tests/integration/defs/accuracy/test_musespark_open.py` modified +5/-3 (8 lines); hunks: -14,9 +14,11。
- 代码 diff 细节:
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +12/-7 (19 lines); hunks: -7,7 +7,7 @@ SPDX-License-Identifier: Apache-2.0; -17,7 +17,7 @@ The configuration walkthrough focuses on the validated aggrega...
  - `tests/integration/defs/accuracy/test_musespark_open.py` modified +5/-3 (8 lines); hunks: -14,9 +14,11
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +12/-7
  - tests: `tests/integration/defs/accuracy/test_musespark_open.py` modified +5/-3
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/accuracy/test_musespark_open.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22954 - [TRTLLM-18260][feat] Serve the System One and OpenAI Decisions text APIs

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22954
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/extensions/musespark.py`；关联提交 `c5cb2c5b2ebb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+5774/-29，可读 patch 6107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/extensions/musespark.py` modified +4/-0 (4 lines); hunks: -70,6 +70,10 @@ class MuseSparkServingExtension(ServingExtension):; symbols: MuseSparkServingExtension, normalize_reasoning_effort, decision_unavailable_reason, apply_chat_extensions，涉及 `MuseSparkServingExtension, normalize_reasoning_effort, decision_unavailable_reason`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/extensions/musespark.py` modified +4/-0 (4 lines); hunks: -70,6 +70,10 @@ class MuseSparkServingExtension(ServingExtension):; symbols: MuseSparkServingExtension, normalize_reasoning_effort, decision_unavailable_reason, apply_chat_extensions
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/extensions/musespark.py
@@ -70,6 +70,10 @@ class MuseSparkServingExtension(ServingExtension):
+    def decision_unavailable_reason(self) -> Optional[str]:
+        """Muse Spark always opens a recipient/reasoning header before the answer."""
+        return "Muse Spark emits reasoning and recipient headers before the answer token"
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/extensions/musespark.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/serve/extensions/musespark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23635 - [TRTLLM-18344][test] Add Muse Spark Open two-node stress coverage

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23635
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml`；关联提交 `24bc9de94656`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+149/-16，可读 patch 258 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml` added +86/-0 (86 lines); hunks: -0,0 +1,86。
- 代码 diff 细节:
  - `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml` added +86/-0 (86 lines); hunks: -0,0 +1,86
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml` added +86/-0
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/stress_test/disaggregated/configs/muse_spark_open_1p1d_tp4_ep4.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23544 - [TRTLLM-17994][fix] Muse Spark Open: pass the drafter's inputs through the multimodal wrapper and opt into breakable prefill graphs

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23544
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md`, `examples/musespark_open/spec_dflash.yaml`, `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py`, `tensorrt_llm/_torch/models/musespark_open_vision.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open_vision.py` 等 6 个文件；关联提交 `6ff49592bb16`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+215/-17，可读 patch 373 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +25/-7 (32 lines); hunks: -1135,8 +1135,17 @@ class MuseSparkForConditionalGeneration(MultimodalModelMi...; -1298,16 +1307,25 @@ def get_language_model_extra_forward_kwargs(; symbols: MuseSparkForConditionalGeneration, get_language_model_extra_forward_kwargs, load_weights，涉及 `MuseSparkForConditionalGeneration, get_language_model_extra_forward_kwargs, load_weights`；`tensorrt_llm/_torch/models/musespark_open_vision.py` modified +4/-0 (4 lines); hunks: -357,6 +357,10 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`；`tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +94/-6 (100 lines); hunks: -1340,39 +1340,89 @@ def test_the_merge_hooks_are_the_raw_embedding_and_the_e...; -1391,6 +1441,44 @@ def test_the_mixins_opt_in_features_stay_off():; symbols: test_the_merge_hooks_are_the_raw_embedding_and_the_embed_carrying_ids, test_spec_metadata_and_lora_params_reach_the_decoder, test_speculative_decoding_and_lora_arguments_reach_the_decoder, test_a_media_step_passes_the_prompt_ids_beside_the_merged_embeddings，涉及 `test_the_merge_hooks_are_the_raw_embedding_and_the_embed_carrying_ids, test_spec_metadata_and_lora_params_reach_the_decoder, test_speculative_decoding_and_lora_arguments_reach_the_decoder`；`docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +43/-3 (46 lines); hunks: -196,9 +196,22 @@ speculative_config:; -244,7 +257,7 @@ Compared with the recommended settings above:。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +25/-7 (32 lines); hunks: -1135,8 +1135,17 @@ class MuseSparkForConditionalGeneration(MultimodalModelMi...; -1298,16 +1307,25 @@ def get_language_model_extra_forward_kwargs(; symbols: MuseSparkForConditionalGeneration, get_language_model_extra_forward_kwargs, load_weights
  - `tensorrt_llm/_torch/models/musespark_open_vision.py` modified +4/-0 (4 lines); hunks: -357,6 +357,10 @@ def __init__(; symbols: __init__, forward
  - `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +94/-6 (100 lines); hunks: -1340,39 +1340,89 @@ def test_the_merge_hooks_are_the_raw_embedding_and_the_e...; -1391,6 +1441,44 @@ def test_the_mixins_opt_in_features_stay_off():; symbols: test_the_merge_hooks_are_the_raw_embedding_and_the_embed_carrying_ids, test_spec_metadata_and_lora_params_reach_the_decoder, test_speculative_decoding_and_lora_arguments_reach_the_decoder, test_a_media_step_passes_the_prompt_ids_beside_the_merged_embeddings
  - `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +43/-3 (46 lines); hunks: -196,9 +196,22 @@ speculative_config:; -244,7 +257,7 @@ Compared with the recommended settings above:
  - `tests/unittest/_torch/modeling/test_modeling_musespark_open_vision.py` modified +37/-0 (37 lines); hunks: -22,6 +22,7; -952,3 +953,39 @@ def recording_create(backend_name, *args, **kwargs):; symbols: recording_create, TestLayerRegistry, test_the_breakable_prefill_registry_check_accepts_the_tower
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_musespark_open_omni.py` modified +25/-7; `tensorrt_llm/_torch/models/musespark_open_vision.py` modified +4/-0
  - tests: `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py` modified +94/-6; `tests/unittest/_torch/modeling/test_modeling_musespark_open_vision.py` modified +37/-0
  - docs: `docs/source/deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md` modified +43/-3; `examples/musespark_open/spec_dflash.yaml` modified +6/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_musespark_open_omni_textpath.py`, `tests/unittest/_torch/modeling/test_modeling_musespark_open_vision.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
