# vLLM Muse Glimmer 模型 PR 优化历史

## 在 B300 上复验 PR #68021

2026-12-07，在一张 NVIDIA B300 SXM6 AC（PyTorch 2.14.1+cu130）上，用固定种子生成 32 × 32 × 8 的位置表，执行原始 `_get_pos_emb_layout` 和 `_get_pos_emb`。对 6 × 10、22 × 286、96 × 170 三种矩形网格，CUDA 索引、加权和归约相对独立 CPU FP64 `grid_sample` 的最大绝对误差，FP64 表为 8.40 × 10⁻⁶ 以内，FP32 表为 8.50 × 10⁻⁶ 以内，均低于 5 × 10⁻⁵ 的门槛。相同输入下，PR 父版本在矩形上的最大误差为 2.73–5.16。32 × 32 方形对照中两版误差均为零。本次覆盖使用合成权重的视觉位置插值。[固定版本推理路径](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/model_executor/models/muse_glimmer.py#L553) · [上游训练端参考测试](https://github.com/vllm-project/vllm/blob/88456c78cedb8a7c5c32f6d33013ff41f299e2e9/tests/models/multimodal/generation/test_muse_vision_encoders.py#L107)

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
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

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 18
- 原文档显式引用补充 PR 数: 20
- 当前文档总 PR 数: 38
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #51655 - Add Muse Glimmer model support

- 链接: https://github.com/vllm-project/vllm/pull/51655
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/tool_chat_template_muse_glimmer.jinja`, `tests/tool_use/test_muse_glimmer.py`, `tests/tool_use/test_muse_glimmer_parse_delta.py`, `vllm/model_executor/models/muse_glimmer.py`, `vllm/reasoning/muse_glimmer_reasoning_parser.py` 等 6 个文件；关联提交 `6adad0876758`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 21 个文件，+4333/-16，可读 patch 4534 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` added +1649/-0 (1649 lines); hunks: -0,0 +1,1649; symbols: _text_config, _vision_config, _muse_glimmer_has_vision, MuseGlimmerImagePixelInputs，涉及 `_text_config, _vision_config, _muse_glimmer_has_vision`；`vllm/transformers_utils/processors/muse_glimmer.py` added +582/-0 (582 lines); hunks: -0,0 +1,582; symbols: _grid_size, MuseGlimmerImageProcessor, __init__, _to_norm_tensor，涉及 `_grid_size, MuseGlimmerImageProcessor, __init__`；`vllm/tool_parsers/muse_glimmer_tool_parser.py` added +501/-0 (501 lines); hunks: -0,0 +1,501; symbols: _decode_value, _iter_messages, _trailing_partial_marker_len, _safe_open_body，涉及 `_decode_value, _iter_messages, _trailing_partial_marker_len`；`vllm/transformers_utils/configs/muse_glimmer.py` added +389/-0 (389 lines); hunks: -0,0 +1,389; symbols: _default_no_rope_layers, MuseGlimmerTextConfig, __init__, MuseGlimmerVisionConfig，涉及 `_default_no_rope_layers, MuseGlimmerTextConfig, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` added +1649/-0 (1649 lines); hunks: -0,0 +1,1649; symbols: _text_config, _vision_config, _muse_glimmer_has_vision, MuseGlimmerImagePixelInputs
  - `vllm/transformers_utils/processors/muse_glimmer.py` added +582/-0 (582 lines); hunks: -0,0 +1,582; symbols: _grid_size, MuseGlimmerImageProcessor, __init__, _to_norm_tensor
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` added +501/-0 (501 lines); hunks: -0,0 +1,501; symbols: _decode_value, _iter_messages, _trailing_partial_marker_len, _safe_open_body
  - `vllm/transformers_utils/configs/muse_glimmer.py` added +389/-0 (389 lines); hunks: -0,0 +1,389; symbols: _default_no_rope_layers, MuseGlimmerTextConfig, __init__, MuseGlimmerVisionConfig
  - `vllm/reasoning/muse_glimmer_reasoning_parser.py` added +327/-0 (327 lines); hunks: -0,0 +1,327; symbols: _current_assistant_turn, _trim_open_body, MuseGlimmerReasoningParser, __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` added +1649/-0; `vllm/transformers_utils/processors/muse_glimmer.py` added +582/-0; `vllm/tool_parsers/muse_glimmer_tool_parser.py` added +501/-0; `vllm/transformers_utils/configs/muse_glimmer.py` added +389/-0; `vllm/reasoning/muse_glimmer_reasoning_parser.py` added +327/-0
  - tests: `tests/tool_use/test_muse_glimmer.py` added +386/-0; `tests/tool_use/test_muse_glimmer_parse_delta.py` added +187/-0
  - docs: `examples/tool_chat_template_muse_glimmer.jinja` added +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_use/test_muse_glimmer.py`, `tests/tool_use/test_muse_glimmer_parse_delta.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52827 - [MM] Keep more metadata tensors on CPU

- 链接: https://github.com/vllm-project/vllm/pull/52827
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `deeeae75d0e4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+148/-83，可读 patch 592 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +6/-2 (8 lines); hunks: -378,12 +378,16 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config，涉及 `_get_mm_fields_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +6/-2 (8 lines); hunks: -378,12 +378,16 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +6/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53093 - [MM] Remove text components from ProcessorInputs

- 链接: https://github.com/vllm-project/vllm/pull/53093
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `b00f475f09b7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 92 个文件，+220/-806，可读 patch 2780 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +0/-13 (13 lines); hunks: -262,23 +262,11 @@ def get_dummy_mm_data(; -366,7 +354,6 @@ def _call_hf_processor(; symbols: get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _apply_hf_processor_text_only, _call_hf_processor，涉及 `get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _apply_hf_processor_text_only`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +0/-13 (13 lines); hunks: -262,23 +262,11 @@ def get_dummy_mm_data(; -366,7 +354,6 @@ def _call_hf_processor(; symbols: get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _apply_hf_processor_text_only, _call_hf_processor
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +0/-13
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53275 - [MM] Simplify _apply_hf_processor_main

- 链接: https://github.com/vllm-project/vllm/pull/53275
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `0b19ebcacd0e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 90 个文件，+1810/-1668，可读 patch 5614 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +15/-7 (22 lines); hunks: -262,21 +262,27 @@ def get_dummy_mm_data(; -354,7 +360,9 @@ def _call_hf_processor(; symbols: get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _call_hf_processor, _apply_hf_processor_main，涉及 `get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _call_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +15/-7 (22 lines); hunks: -262,21 +262,27 @@ def get_dummy_mm_data(; -354,7 +360,9 @@ def _call_hf_processor(; symbols: get_dummy_mm_data, MuseGlimmerMultiModalProcessor, _call_hf_processor, _apply_hf_processor_main
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +15/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53372 - [MM] Simplify prompt updates: replace `PromptSeq` with `list[int]`

- 链接: https://github.com/vllm-project/vllm/pull/53372
- 状态/时间: merged / 2026-08-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `ebcd60646741`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+830/-854，可读 patch 3481 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +2/-2 (4 lines); hunks: -407,7 +407,7 @@ def _get_prompt_updates(; -417,7 +417,7 @@ def image_replacement(item_idx: int) -> PromptUpdateDetails[...; symbols: _get_prompt_updates, image_replacement, video_replacement，涉及 `_get_prompt_updates, image_replacement, video_replacement`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +2/-2 (4 lines); hunks: -407,7 +407,7 @@ def _get_prompt_updates(; -417,7 +417,7 @@ def image_replacement(item_idx: int) -> PromptUpdateDetails[...; symbols: _get_prompt_updates, image_replacement, video_replacement
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -407,7 +407,7 @@ def _get_prompt_updates(
-        def image_replacement(item_idx: int) -> PromptUpdateDetails[list[int]]:
+        def image_replacement(item_idx: int) -> PromptUpdateDetails:
@@ -417,7 +417,7 @@ def image_replacement(item_idx: int) -> PromptUpdateDetails[list[int]]:
-        def video_replacement(item_idx: int) -> PromptUpdateDetails[list[int]]:
+        def video_replacement(item_idx: int) -> PromptUpdateDetails:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53513 - [Bugfix][LoRA] Add multimodal module mapping for Muse-Glimmer

- 链接: https://github.com/vllm-project/vllm/pull/53513
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `8c2bbe00d58a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+11/-0，可读 patch 22 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +11/-0 (11 lines); hunks: -69,6 +69,7; -1646,3 +1647,13 @@ def compute_logits(self, hidden_states: torch.Tensor) ->...; symbols: compute_logits, load_weights, get_mm_mapping，涉及 `compute_logits, load_weights, get_mm_mapping`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +11/-0 (11 lines); hunks: -69,6 +69,7; -1646,3 +1647,13 @@ def compute_logits(self, hidden_states: torch.Tensor) ->...; symbols: compute_logits, load_weights, get_mm_mapping
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +11/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54492 - [Frontend] Move engine/protocol.py out openai folder

- 链接: https://github.com/vllm-project/vllm/pull/54492
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/reasoning/muse_glimmer_reasoning_parser.py`, `vllm/tool_parsers/muse_glimmer_tool_parser.py`；关联提交 `eeb549a74dbf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 194 个文件，+550/-585，可读 patch 3199 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +5/-5 (10 lines); hunks: -42,18 +42,18；`vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -19,8 +19,8。
- 代码 diff 细节:
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +5/-5 (10 lines); hunks: -42,18 +42,18
  - `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +1/-1 (2 lines); hunks: -19,8 +19,8
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +5/-5; `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/tool_parsers/muse_glimmer_tool_parser.py`, `vllm/reasoning/muse_glimmer_reasoning_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54262 - [Mypy] Fix typing for M models

- 链接: https://github.com/vllm-project/vllm/pull/54262
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `76f3249fbdff`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+513/-201，可读 patch 1823 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +21/-7 (28 lines); hunks: -45,7 +45,11; -241,12 +245,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, _get_mm_fields_config, _get_prompt_updates, image_replacement，涉及 `get_dummy_mm_data, _get_mm_fields_config, _get_prompt_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +21/-7 (28 lines); hunks: -45,7 +45,11; -241,12 +245,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, _get_mm_fields_config, _get_prompt_updates, image_replacement
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +21/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- 链接: https://github.com/vllm-project/vllm/pull/52136
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_use/test_muse_glimmer.py`, `vllm/model_executor/models/muse_glimmer.py`；关联提交 `8c1557a79c53`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2002 个文件，+15050/-14295，可读 patch 84301 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +7/-6 (13 lines); hunks: -114,7 +114,8; -485,15 +486,17 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: _text_config, video_replacement, _muse_glimmer_use_qk_norm, _muse_glimmer_use_attn_output_gate，涉及 `_text_config, video_replacement, _muse_glimmer_use_qk_norm`；`tests/tool_use/test_muse_glimmer.py` modified +2/-1 (3 lines); hunks: -220,7 +220,8 @@ def test_reasoning_then_parallel_calls():; symbols: test_reasoning_then_parallel_calls, _stream，涉及 `test_reasoning_then_parallel_calls, _stream`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +7/-6 (13 lines); hunks: -114,7 +114,8; -485,15 +486,17 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: _text_config, video_replacement, _muse_glimmer_use_qk_norm, _muse_glimmer_use_attn_output_gate
  - `tests/tool_use/test_muse_glimmer.py` modified +2/-1 (3 lines); hunks: -220,7 +220,8 @@ def test_reasoning_then_parallel_calls():; symbols: test_reasoning_then_parallel_calls, _stream
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +7/-6
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `tests/tool_use/test_muse_glimmer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53610 - [MM] Further cleanup _apply_hf_processor_main

- 链接: https://github.com/vllm-project/vllm/pull/53610
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `0b9e018fb941`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 74 个文件，+1056/-1331，可读 patch 4358 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +10/-7 (17 lines); hunks: -275,16 +275,18 @@ class MuseGlimmerMultiModalProcessor(; -371,8 +373,9 @@ def _apply_hf_processor_main(; symbols: MuseGlimmerMultiModalProcessor, _apply_hf_processor_main, _get_mm_fields_config，涉及 `MuseGlimmerMultiModalProcessor, _apply_hf_processor_main, _get_mm_fields_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +10/-7 (17 lines); hunks: -275,16 +275,18 @@ class MuseGlimmerMultiModalProcessor(; -371,8 +373,9 @@ def _apply_hf_processor_main(; symbols: MuseGlimmerMultiModalProcessor, _apply_hf_processor_main, _get_mm_fields_config
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +10/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57212 - [CI] Ignore ruff D209, rejoin the docstrings it split, and silence incompatible-rule warnings

- 链接: https://github.com/vllm-project/vllm/pull/57212
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_use/test_muse_glimmer.py`, `vllm/model_executor/models/muse_glimmer.py`；关联提交 `651a88c09ac6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 693 个文件，+2088/-4171，可读 patch 20776 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +3/-6 (9 lines); hunks: -114,8 +114,7; -489,17 +488,15 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: _text_config, video_replacement, _muse_glimmer_use_qk_norm, _muse_glimmer_use_attn_output_gate，涉及 `_text_config, video_replacement, _muse_glimmer_use_qk_norm`；`tests/tool_use/test_muse_glimmer.py` modified +1/-2 (3 lines); hunks: -220,8 +220,7 @@ def test_reasoning_then_parallel_calls():; symbols: test_reasoning_then_parallel_calls, _stream，涉及 `test_reasoning_then_parallel_calls, _stream`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +3/-6 (9 lines); hunks: -114,8 +114,7; -489,17 +488,15 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: _text_config, video_replacement, _muse_glimmer_use_qk_norm, _muse_glimmer_use_attn_output_gate
  - `tests/tool_use/test_muse_glimmer.py` modified +1/-2 (3 lines); hunks: -220,8 +220,7 @@ def test_reasoning_then_parallel_calls():; symbols: test_reasoning_then_parallel_calls, _stream
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +3/-6
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +1/-2
- 验证与风险: 选中的变更文件包含测试 `tests/tool_use/test_muse_glimmer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57576 - [Multimodal] Type dummy options per modality

- 链接: https://github.com/vllm-project/vllm/pull/57576
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `8a5cf5438728`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 93 个文件，+461/-720，可读 patch 3441 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +4/-12 (16 lines); hunks: -45,11 +45,7; -234,7 +230,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data，涉及 `get_dummy_mm_data`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +4/-12 (16 lines); hunks: -45,11 +45,7; -234,7 +230,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +4/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51043 - [MyPy][2/N] Fix mypy errors in small tests/ dirs

- 链接: https://github.com/vllm-project/vllm/pull/51043
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_use/test_muse_glimmer.py`；关联提交 `5dd693122c51`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 71 个文件，+491/-301，可读 patch 2803 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_use/test_muse_glimmer.py` modified +36/-20 (56 lines); hunks: -24,9 +24,11; -61,10 +63,21 @@ class _FakeReq:; symbols: _FakeReq, _req, _fake_req, test_single_tool_call_after_reasoning，涉及 `_FakeReq, _req, _fake_req`。
- 代码 diff 细节:
  - `tests/tool_use/test_muse_glimmer.py` modified +36/-20 (56 lines); hunks: -24,9 +24,11; -61,10 +63,21 @@ class _FakeReq:; symbols: _FakeReq, _req, _fake_req, test_single_tool_call_after_reasoning
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +36/-20
- 验证与风险: 选中的变更文件包含测试 `tests/tool_use/test_muse_glimmer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #60522 - [Misc] mv chat_utils.py to renderers.

- 链接: https://github.com/vllm-project/vllm/pull/60522
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/tool_parsers/muse_glimmer_tool_parser.py`；关联提交 `c1692c85f162`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 101 个文件，+185/-187，可读 patch 1564 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +1/-1 (2 lines); hunks: -41,7 +41,6; -56,6 +55,7。
- 代码 diff 细节:
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +1/-1 (2 lines); hunks: -41,7 +41,6; -56,6 +55,7
- 关键代码摘录:

```diff
diff -- vllm/tool_parsers/muse_glimmer_tool_parser.py
@@ -41,7 +41,6 @@
-from vllm.entrypoints.chat_utils import make_tool_call_id
@@ -56,6 +55,7 @@
+from vllm.renderers.chat_utils import make_tool_call_id
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/tool_parsers/muse_glimmer_tool_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57322 - [Frontend] Support CustomToolCall in the non-Harmony Responses API

- 链接: https://github.com/vllm-project/vllm/pull/57322
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_use/test_muse_glimmer.py`, `vllm/tool_parsers/muse_glimmer_tool_parser.py`；关联提交 `83773ecdf3ce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+698/-72，可读 patch 1342 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-2 (9 lines); hunks: -38,7 +38,7; -228,7 +228,12 @@ def adjust_request(; symbols: adjust_request，涉及 `adjust_request`；`tests/tool_use/test_muse_glimmer.py` modified +13/-0 (13 lines); hunks: -29,6 +29,7; -400,3 +401,15 @@ def test_exact_match_kept():; symbols: test_exact_match_kept, test_named_custom_tool_choice_skips_structured_outputs，涉及 `test_exact_match_kept, test_named_custom_tool_choice_skips_structured_outputs`。
- 代码 diff 细节:
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-2 (9 lines); hunks: -38,7 +38,7; -228,7 +228,12 @@ def adjust_request(; symbols: adjust_request
  - `tests/tool_use/test_muse_glimmer.py` modified +13/-0 (13 lines); hunks: -29,6 +29,7; -400,3 +401,15 @@ def test_exact_match_kept():; symbols: test_exact_match_kept, test_named_custom_tool_choice_skips_structured_outputs
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-2
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +13/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_use/test_muse_glimmer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #61302 - [Doc] Host model recipes in recipes/

- 链接: https://github.com/vllm-project/vllm/pull/61302
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Glimmer-30B.yaml`；关联提交 `b51564864122`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 193 个文件，+44859/-6，可读 patch 45089 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/meta-models/Muse-Glimmer-30B.yaml` added +380/-0 (380 lines); hunks: -0,0 +1,380。
- 代码 diff 细节:
  - `recipes/models/meta-models/Muse-Glimmer-30B.yaml` added +380/-0 (380 lines); hunks: -0,0 +1,380
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `recipes/models/meta-models/Muse-Glimmer-30B.yaml` added +380/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/meta-models/Muse-Glimmer-30B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #62207 - [Frontend] Add Muse Spark Open reasoning and tool parsers

- 链接: https://github.com/vllm-project/vllm/pull/62207
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_use/test_muse_glimmer.py`, `vllm/reasoning/muse_glimmer_reasoning_parser.py`, `vllm/tool_parsers/muse_glimmer_tool_parser.py`；关联提交 `3497d72a72cc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+3141/-827，可读 patch 4097 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-500 (507 lines); hunks: -1,506 +1,13; symbols: _decode_value, _iter_messages, _trailing_partial_marker_len, _safe_open_body，涉及 `_decode_value, _iter_messages, _trailing_partial_marker_len`；`vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +4/-321 (325 lines); hunks: -1,327 +1,10; symbols: _current_assistant_turn, _trim_open_body, MuseGlimmerReasoningParser, __init__，涉及 `_current_assistant_turn, _trim_open_body, MuseGlimmerReasoningParser`；`tests/tool_use/test_muse_glimmer.py` modified +19/-0 (19 lines); hunks: -413,3 +413,22 @@ def test_named_custom_tool_choice_skips_structured_outputs():; symbols: test_named_custom_tool_choice_skips_structured_outputs, test_recipient_less_content_keeps_glimmer_behavior，涉及 `test_named_custom_tool_choice_skips_structured_outputs, test_recipient_less_content_keeps_glimmer_behavior`。
- 代码 diff 细节:
  - `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-500 (507 lines); hunks: -1,506 +1,13; symbols: _decode_value, _iter_messages, _trailing_partial_marker_len, _safe_open_body
  - `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +4/-321 (325 lines); hunks: -1,327 +1,10; symbols: _current_assistant_turn, _trim_open_body, MuseGlimmerReasoningParser, __init__
  - `tests/tool_use/test_muse_glimmer.py` modified +19/-0 (19 lines); hunks: -413,3 +413,22 @@ def test_named_custom_tool_choice_skips_structured_outputs():; symbols: test_named_custom_tool_choice_skips_structured_outputs, test_recipient_less_content_keeps_glimmer_behavior
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/tool_parsers/muse_glimmer_tool_parser.py` modified +7/-500; `vllm/reasoning/muse_glimmer_reasoning_parser.py` modified +4/-321
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +19/-0
- 验证与风险: 选中的变更文件包含测试 `tests/tool_use/test_muse_glimmer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #60823 - [Chore] Port more vendored configs and processors to upstream Transformers

- 链接: https://github.com/vllm-project/vllm/pull/60823
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `19997aac51d9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+514/-2688，可读 patch 4293 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/transformers_utils/processors/muse_glimmer.py` removed +0/-582 (582 lines); hunks: -1,582 +0,0; symbols: _grid_size, MuseGlimmerImageProcessor, __init__, _to_norm_tensor，涉及 `_grid_size, MuseGlimmerImageProcessor, __init__`；`vllm/model_executor/models/muse_glimmer.py` modified +150/-425 (575 lines); hunks: -39,9 +39,8; -83,7 +82,6; symbols: _text_config, _vision_config, _muse_glimmer_has_vision, MuseGlimmerImagePixelInputs，涉及 `_text_config, _vision_config, _muse_glimmer_has_vision`；`vllm/transformers_utils/configs/muse_glimmer.py` removed +0/-389 (389 lines); hunks: -1,389 +0,0; symbols: _default_no_rope_layers, MuseGlimmerTextConfig, __init__, MuseGlimmerVisionConfig，涉及 `_default_no_rope_layers, MuseGlimmerTextConfig, __init__`。
- 代码 diff 细节:
  - `vllm/transformers_utils/processors/muse_glimmer.py` removed +0/-582 (582 lines); hunks: -1,582 +0,0; symbols: _grid_size, MuseGlimmerImageProcessor, __init__, _to_norm_tensor
  - `vllm/model_executor/models/muse_glimmer.py` modified +150/-425 (575 lines); hunks: -39,9 +39,8; -83,7 +82,6; symbols: _text_config, _vision_config, _muse_glimmer_has_vision, MuseGlimmerImagePixelInputs
  - `vllm/transformers_utils/configs/muse_glimmer.py` removed +0/-389 (389 lines); hunks: -1,389 +0,0; symbols: _default_no_rope_layers, MuseGlimmerTextConfig, __init__, MuseGlimmerVisionConfig
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/transformers_utils/processors/muse_glimmer.py` removed +0/-582; `vllm/model_executor/models/muse_glimmer.py` modified +150/-425; `vllm/transformers_utils/configs/muse_glimmer.py` removed +0/-389
- 验证与风险: runtime 路径改动集中在 `vllm/transformers_utils/processors/muse_glimmer.py`, `vllm/model_executor/models/muse_glimmer.py`, `vllm/transformers_utils/configs/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #64920 - [Model] Muse Glimmer: reuse in-tree RMSNorm / GemmaRMSNorm

- 链接: https://github.com/vllm-project/vllm/pull/64920
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `f4aeb1cb8b29`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+20/-50，可读 patch 128 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +20/-50 (70 lines); hunks: -54,6 +54,7; -343,41 +344,6 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: video_replacement, MuseGlimmerRMSNorm, __init__, _norm，涉及 `video_replacement, MuseGlimmerRMSNorm, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +20/-50 (70 lines); hunks: -54,6 +54,7; -343,41 +344,6 @@ def video_replacement(item_idx: int) -> PromptUpdateDetails:; symbols: video_replacement, MuseGlimmerRMSNorm, __init__, _norm
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +20/-50
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #61448 - [ROCm][Model] Add fusions for Muse Glimmer for AMD backend

- 链接: https://github.com/vllm-project/vllm/pull/61448
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py`, `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py`, `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py`；关联提交 `266e163d1e80`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+700/-4，可读 patch 765 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: _zero_weight, _fused_muse_qk_rope_cache_impl, _fused_muse_qk_rope_cache_fake, MuseGlimmerQkRopeCachePattern，涉及 `_zero_weight, _fused_muse_qk_rope_cache_impl, _fused_muse_qk_rope_cache_fake`；`tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py` added +135/-0 (135 lines); hunks: -0,0 +1,135; symbols: _IdentityAttention, forward, _make_layer, _TwoMuseLayers，涉及 `_IdentityAttention, forward, _make_layer`；`vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: MuseSandwichNormPattern, __init__, pattern, _pattern，涉及 `MuseSandwichNormPattern, __init__, pattern`。
- 代码 diff 细节:
  - `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: _zero_weight, _fused_muse_qk_rope_cache_impl, _fused_muse_qk_rope_cache_fake, MuseGlimmerQkRopeCachePattern
  - `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py` added +135/-0 (135 lines); hunks: -0,0 +1,135; symbols: _IdentityAttention, forward, _make_layer, _TwoMuseLayers
  - `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: MuseSandwichNormPattern, __init__, pattern, _pattern
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py` added +274/-0; `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` added +101/-0
  - tests: `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py` added +135/-0
- 验证与风险: 选中的变更文件包含测试 `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- 链接: https://github.com/vllm-project/vllm/pull/65158
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_use/test_muse_glimmer.py`, `tests/tool_use/test_muse_glimmer_parse_delta.py`, `vllm/model_executor/models/muse_glimmer.py`；关联提交 `9b9bd049a736`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1847 个文件，+15690/-15306，可读 patch 84674 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +16/-16 (32 lines); hunks: -2,27 +2,27; -107,9 +107,9; symbols: _text_config，涉及 `_text_config`；`tests/tool_use/test_muse_glimmer.py` modified +7/-7 (14 lines); hunks: -11,15 +11,15; -73,7 +73,7 @@ def _fake_req() -> ChatCompletionRequest:; symbols: _fake_req, _req, _call, test_reasoning_then_parallel_calls，涉及 `_fake_req, _req, _call`；`tests/tool_use/test_muse_glimmer_parse_delta.py` modified +4/-4 (8 lines); hunks: -4,11 +4,11。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +16/-16 (32 lines); hunks: -2,27 +2,27; -107,9 +107,9; symbols: _text_config
  - `tests/tool_use/test_muse_glimmer.py` modified +7/-7 (14 lines); hunks: -11,15 +11,15; -73,7 +73,7 @@ def _fake_req() -> ChatCompletionRequest:; symbols: _fake_req, _req, _call, test_reasoning_then_parallel_calls
  - `tests/tool_use/test_muse_glimmer_parse_delta.py` modified +4/-4 (8 lines); hunks: -4,11 +4,11
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +16/-16
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +7/-7; `tests/tool_use/test_muse_glimmer_parse_delta.py` modified +4/-4
- 验证与风险: 选中的变更文件包含测试 `tests/tool_use/test_muse_glimmer.py`, `tests/tool_use/test_muse_glimmer_parse_delta.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/tool_chat_template_muse_glimmer.jinja`, `recipes/models/meta-models/Muse-Glimmer-30B.yaml`, `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py`, `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py`, `vllm/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py` 等 8 个文件；关联提交 `1bd28e713bb9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+78/-100，可读 patch 268 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \；`docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm；`docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:；`requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \。
- 代码 diff 细节:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66608 - [Bugfix][Multimodal] Pass only the video count to get_num_frames_with_most_features

- 链接: https://github.com/vllm-project/vllm/pull/66608
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `b6f417fcd1c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+154/-131，可读 patch 714 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +6/-6 (12 lines); hunks: -165,7 +165,9 @@ def get_mm_max_tokens_per_item(; -185,11 +187,9 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_mm_max_tokens_per_item, get_image_size_with_most_features, get_num_frames_with_most_features, get_dummy_mm_data，涉及 `get_mm_max_tokens_per_item, get_image_size_with_most_features, get_num_frames_with_most_features`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +6/-6 (12 lines); hunks: -165,7 +165,9 @@ def get_mm_max_tokens_per_item(; -185,11 +187,9 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_mm_max_tokens_per_item, get_image_size_with_most_features, get_num_frames_with_most_features, get_dummy_mm_data
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +6/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #64822 - [Perf][Model] Muse vision encoders: no GPU CPU syncs, build Glimmer's vision prep once per call

- 链接: https://github.com/vllm-project/vllm/pull/64822
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `63e75b2093c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+464/-140，可读 patch 774 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +135/-114 (249 lines); hunks: -84,6 +84,7; -535,132 +536,134 @@ def __init__(self, config: MuseGlimmerConfig, prefix: st...; symbols: __init__, _make_2d_rope, _get_pos_emb, _get_pos_emb_layout，涉及 `__init__, _make_2d_rope, _get_pos_emb`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +135/-114 (249 lines); hunks: -84,6 +84,7; -535,132 +536,134 @@ def __init__(self, config: MuseGlimmerConfig, prefix: st...; symbols: __init__, _make_2d_rope, _get_pos_emb, _get_pos_emb_layout
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +135/-114
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68021 - [Bugfix] Muse Glimmer: fix vision embedding order

- 状态/时间: merged / 2026-11-17T14:19:17Z
- 人工通读全部 2 个文件的改动，+7/−4，完整 diff 共 40 行。[上游 PR](https://github.com/vllm-project/vllm/pull/68021)

训练端按高度在前的 xy 网格采样视觉位置表。原先推理端双线性插值后的位置嵌入展平顺序与训练端不一致。

MuseGlimmerVisionEncoder._get_pos_emb_layout 在计算采样索引和权重前交换高、宽。测试参考实现也按 pos_h、pos_w 的顺序调用 torch.meshgrid。 [固定版本源码](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/model_executor/models/muse_glimmer.py#L558)

```python
grid_height, grid_width = grid_width, grid_height
```

改动涉及 muse_glimmer.py 和 tests/models/multimodal/generation/test_muse_vision_encoders.py。CUDA 测试用随机 float64 位置表与 align_corners=False 的 grid_sample 逐值对照。矩形网格可暴露横纵坐标转置。

### PR #67972 - [Bugfix][Tool Parser][Rust Frontend] Muse: map ` . ` back to a registered bare tool

- 链接: https://github.com/vllm-project/vllm/pull/67972
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/tool_use/test_muse_glimmer.py`；关联提交 `014649a2c8c5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+188/-25，可读 patch 285 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/tool_use/test_muse_glimmer.py` modified +7/-0 (7 lines); hunks: -366,6 +366,13 @@ def test_doubled_bare_name_collapses():; symbols: test_doubled_bare_name_collapses, test_bare_name_with_any_suffix_collapses, test_namespaced_name_preserved，涉及 `test_doubled_bare_name_collapses, test_bare_name_with_any_suffix_collapses, test_namespaced_name_preserved`；`vllm/tool_parsers/muse_tool_parser.py` modified +16/-4 (20 lines); hunks: -334,9 +334,13 @@ def _normalize_name(emitted: str, registered: set[str]) ->...; -346,7 +350,15 @@ def _normalize_name(emitted: str, registered: set[str]) ->...; symbols: _normalize_name，涉及 `_normalize_name`。
- 代码 diff 细节:
  - `tests/tool_use/test_muse_glimmer.py` modified +7/-0 (7 lines); hunks: -366,6 +366,13 @@ def test_doubled_bare_name_collapses():; symbols: test_doubled_bare_name_collapses, test_bare_name_with_any_suffix_collapses, test_namespaced_name_preserved
  - `vllm/tool_parsers/muse_tool_parser.py` modified +16/-4 (20 lines); hunks: -334,9 +334,13 @@ def _normalize_name(emitted: str, registered: set[str]) ->...; -346,7 +350,15 @@ def _normalize_name(emitted: str, registered: set[str]) ->...; symbols: _normalize_name
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/tool_use/test_muse_glimmer.py` modified +7/-0
  - runtime: `vllm/tool_parsers/muse_tool_parser.py` modified +16/-4
- 验证与风险: 选中的变更文件包含测试 `tests/tool_use/test_muse_glimmer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #70858 - [CI] Add pre-commit dead code check using unref

- 链接: https://github.com/vllm-project/vllm/pull/70858
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/muse_glimmer.py`；关联提交 `0e7d89931640`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 194 个文件，+1870/-581，可读 patch 4925 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/muse_glimmer.py` modified +0/-3 (3 lines); hunks: -51,7 +51,6; -104,8 +103,6; symbols: _text_config，涉及 `_text_config`。
- 代码 diff 细节:
  - `vllm/model_executor/models/muse_glimmer.py` modified +0/-3 (3 lines); hunks: -51,7 +51,6; -104,8 +103,6; symbols: _text_config
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/muse_glimmer.py
@@ -51,7 +51,6 @@
-from vllm.logger import init_logger
@@ -104,8 +103,6 @@
-logger = init_logger(__name__)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/muse_glimmer.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #73017 - [CI] Run the API server tests on both frontends from `tests/entrypoints/e2e`

- 链接: https://github.com/vllm-project/vllm/pull/73017
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py`, `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py`；关联提交 `d7530769bbcf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 435 个文件，+5228/-4497，可读 patch 11981 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py` renamed +0/-0 (0 lines)；`tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py` renamed +0/-0 (0 lines)；`.buildkite/test_areas/entrypoints.yaml` modified +176/-90 (266 lines); hunks: -33,13 +33,15 @@ steps:; -52,6 +54,46 @@ steps:；`.buildkite/intel_jobs/entrypoints_intel.yaml` modified +84/-58 (142 lines); hunks: -18,16 +18,15 @@ steps:; -43,16 +42,16 @@ steps:。
- 代码 diff 细节:
  - `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py` renamed +0/-0 (0 lines)
  - `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py` renamed +0/-0 (0 lines)
  - `.buildkite/test_areas/entrypoints.yaml` modified +176/-90 (266 lines); hunks: -33,13 +33,15 @@ steps:; -52,6 +54,46 @@ steps:
  - `.buildkite/intel_jobs/entrypoints_intel.yaml` modified +84/-58 (142 lines); hunks: -18,16 +18,15 @@ steps:; -43,16 +42,16 @@ steps:
  - `.buildkite/test_areas/model_executor.yaml` modified +6/-6 (12 lines); hunks: -17,7 +17,7 @@ steps:; -29,7 +29,7 @@ steps:
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py` renamed +0/-0; `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py` renamed +0/-0
  - runtime: `.buildkite/test_areas/entrypoints.yaml` modified +176/-90; `.buildkite/intel_jobs/entrypoints_intel.yaml` modified +84/-58; `.buildkite/test_areas/model_executor.yaml` modified +6/-6
- 验证与风险: 选中的变更文件包含测试 `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer.py`, `tests/entrypoints/unit_tests/tool_use/test_muse_glimmer_parse_delta.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67111 - [Bugfix][Multimodal] Size multimodal profiling from the processor's effective kwargs

- 链接: https://github.com/vllm-project/vllm/pull/67111
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_muse_glimmer.py`；关联提交 `e70e2c1516f1`
- 自动提取（不是人工审计）: GitHub files API，17 个文件，+2206/-177，可读补丁 2912 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/75897
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`；关联提交 `4ad0b8659f1b`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+197/-0，可读补丁 198 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/75925
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`；关联提交 `3cb6484ce443`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+31/-11，可读补丁 120 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/75957
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`；关联提交 `210f14df5791`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+59/-4，可读补丁 126 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/75696
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/tool_parsers/muse_glimmer_tool_parser.py`；关联提交 `db427dc2d09f`
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+721/-78，可读补丁 1255 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/76086
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/compile/passes/test_muse_glimmer_sandwich_norm_fusion.py`, `tests/models/muse_glimmer/test_amd_nvfp4.py`, `tests/models/muse_glimmer/test_decoder.py`, `tests/models/muse_glimmer/test_decoder_kernels.py`, `vllm/compilation/passes/fusion/muse_glimmer_qk_rope_cache_fusion.py` 等 12 个文件；关联提交 `f84f11ae3ded`
- 自动提取（不是人工审计）: GitHub files API，21 个文件，+1487/-102，可读补丁 1916 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/76016
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_muse_glimmer.py`, `vllm/models/muse_glimmer/common/model.py`；关联提交 `d6448767469f`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+144/-10，可读补丁 223 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/77283
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml`；关联提交 `d7ba924e334e`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+7/-1，可读补丁 29 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/76657
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py`, `vllm/models/muse_glimmer/common/model.py`；关联提交 `f508d14d7151`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+70/-1，可读补丁 128 行。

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

- 链接: https://github.com/vllm-project/vllm/pull/77528
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation_ppl_test/test_muse_glimmer.py`；关联提交 `c15c67d0d653`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+7/-1，可读补丁 42 行。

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

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
