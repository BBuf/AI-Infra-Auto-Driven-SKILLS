# vLLM Nemotron Shortcut 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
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

## PR 覆盖总览

- Git 时间线核对至 [5f121cffb499](https://github.com/vllm-project/vllm/commit/5f121cffb49909094ea8bc34ed6523656296afb0)（2026-12-12）
- git 追溯 PR 数: 19
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 19
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #68198 - [Model] Add Nemotron Shortcut (text, MTP, vision-language)

- 链接: https://github.com/vllm-project/vllm/pull/68198
- 状态/时间: merged / 2026-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/nemotron_shortcut/__init__.py`, `tests/models/nemotron_shortcut/configuration_nemotron4.py`, `tests/models/nemotron_shortcut/moe/__init__.py`, `tests/models/nemotron_shortcut/moe/test_kernels.py`, `tests/models/nemotron_shortcut/moe/test_moe.py` 等 38 个文件；关联提交 `0fa666893b29`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+9593/-0，可读 patch 9694 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/nemotron_shortcut/nvidia/vision.py` added +1140/-0 (1140 lines); hunks: -0,0 +1,1140; symbols: get_video_temporal_patch_size, select_video_frame_count, pad_to_temporal_multiple, group_frames_into_tubelets，涉及 `get_video_temporal_patch_size, select_video_frame_count, pad_to_temporal_multiple`；`vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` added +929/-0 (929 lines); hunks: -0,0 +1,929; symbols: SdsaConfig, decode, prefill, fused，涉及 `SdsaConfig, decode, prefill`；`vllm/models/nemotron_shortcut/nvidia/model.py` added +833/-0 (833 lines); hunks: -0,0 +1,833; symbols: NemotronShortcutAttention, __init__, forward, project，涉及 `NemotronShortcutAttention, __init__, forward`；`vllm/models/nemotron_shortcut/nvidia/gdp.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: gdp_state_dtype, gdp_state_shape, missing_gdp_kernels, gdp_prefill，涉及 `gdp_state_dtype, gdp_state_shape, missing_gdp_kernels`。
- 代码 diff 细节:
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` added +1140/-0 (1140 lines); hunks: -0,0 +1,1140; symbols: get_video_temporal_patch_size, select_video_frame_count, pad_to_temporal_multiple, group_frames_into_tubelets
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` added +929/-0 (929 lines); hunks: -0,0 +1,929; symbols: SdsaConfig, decode, prefill, fused
  - `vllm/models/nemotron_shortcut/nvidia/model.py` added +833/-0 (833 lines); hunks: -0,0 +1,833; symbols: NemotronShortcutAttention, __init__, forward, project
  - `vllm/models/nemotron_shortcut/nvidia/gdp.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: gdp_state_dtype, gdp_state_shape, missing_gdp_kernels, gdp_prefill
  - `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` added +704/-0 (704 lines); hunks: -0,0 +1,704; symbols: DispatchedTokens, dispatch_tokens, run_experts, combine_tokens
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/nemotron_shortcut/nvidia/vision.py` added +1140/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` added +929/-0; `vllm/models/nemotron_shortcut/nvidia/model.py` added +833/-0; `vllm/models/nemotron_shortcut/nvidia/gdp.py` added +766/-0; `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` added +704/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` added +666/-0
- 验证与风险: runtime 路径改动集中在 `vllm/models/nemotron_shortcut/nvidia/vision.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`, `vllm/models/nemotron_shortcut/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #69738 - [Perf][Model] Nemotron Shortcut SDSA: convert NVFP4 K/V once per request by key position

- 链接: https://github.com/vllm-project/vllm/pull/69738
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`；关联提交 `99d66fffac23`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+473/-70，可读 patch 746 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +351/-55 (406 lines); hunks: -4,13 +4,17; -24,7 +28,11; symbols: supported_kv_cache_layouts, _nvfp4_prefill_launches, SdsaAttentionImpl, __init__，涉及 `supported_kv_cache_layouts, _nvfp4_prefill_launches, SdsaAttentionImpl`；`tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +83/-0 (83 lines); hunks: -24,6 +24,7; -453,3 +454,85 @@ def test_union_warm_up(monkeypatch, workspace_init) -> None:; symbols: test_union_warm_up, test_nvfp4_prefill_launches, test_nvfp4_writer_and_conversion_roundtrip，涉及 `test_union_warm_up, test_nvfp4_prefill_launches, test_nvfp4_writer_and_conversion_roundtrip`；`vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +28/-11 (39 lines); hunks: -88,7 +88,7 @@ class SdsaConfig:; -301,21 +301,27 @@ def _token_slots_kernel(; symbols: SdsaConfig, decode, _token_slots_kernel, _token_slots，涉及 `SdsaConfig, decode, _token_slots_kernel`；`vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` modified +11/-4 (15 lines); hunks: -55,10 +55,17 @@ def missing_requirements() -> tuple[str, ...]:; symbols: missing_requirements, has_nvfp4_kv_gather, has_nvfp4_kv_conversion, check_requirements，涉及 `missing_requirements, has_nvfp4_kv_gather, has_nvfp4_kv_conversion`。
- 代码 diff 细节:
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +351/-55 (406 lines); hunks: -4,13 +4,17; -24,7 +28,11; symbols: supported_kv_cache_layouts, _nvfp4_prefill_launches, SdsaAttentionImpl, __init__
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +83/-0 (83 lines); hunks: -24,6 +24,7; -453,3 +454,85 @@ def test_union_warm_up(monkeypatch, workspace_init) -> None:; symbols: test_union_warm_up, test_nvfp4_prefill_launches, test_nvfp4_writer_and_conversion_roundtrip
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +28/-11 (39 lines); hunks: -88,7 +88,7 @@ class SdsaConfig:; -301,21 +301,27 @@ def _token_slots_kernel(; symbols: SdsaConfig, decode, _token_slots_kernel, _token_slots
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` modified +11/-4 (15 lines); hunks: -55,10 +55,17 @@ def missing_requirements() -> tuple[str, ...]:; symbols: missing_requirements, has_nvfp4_kv_gather, has_nvfp4_kv_conversion, check_requirements
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +351/-55; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +28/-11; `vllm/models/nemotron_shortcut/nvidia/sdsa/flashinfer_ops.py` modified +11/-4
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +83/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #69642 - [Bugfix][Nemotron Shortcut] Fix refits and match training video preprocessing

- 链接: https://github.com/vllm-project/vllm/pull/69642
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `tests/models/nemotron_shortcut/test_video_processing.py`, `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`；关联提交 `aec644a8f9e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+424/-95，可读 patch 684 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/nemotron_shortcut/test_video_processing.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: processor, process, test_t1_timestamps_survive_cache, test_loader_labels_and_frame_cap，涉及 `processor, process, test_t1_timestamps_survive_cache`；`vllm/models/nemotron_shortcut/nvidia/vision.py` modified +130/-95 (225 lines); hunks: -11,9 +11,11; -69,6 +71,9; symbols: resize_video_frame, get_video_temporal_patch_size, training_video_frame_times, NemotronShortcutVideoBackend，涉及 `resize_video_frame, get_video_temporal_patch_size, training_video_frame_times`；`tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +15/-0 (15 lines); hunks: -28,6 +28,19; -48,6 +61,8 @@ def run(path, index_topk, **kwargs) -> tuple[list, dict]:; symbols: refit_weight_buckets, run，涉及 `refit_weight_buckets, run`；`vllm/models/nemotron_shortcut/nvidia/model.py` modified +5/-0 (5 lines); hunks: -576,6 +576,8 @@ def mix(self, *projections: torch.Tensor) -> torch.Tensor:; -586,6 +588,9 @@ def check_sdsa_indexer_loaded(model: nn.Module, loaded: set[...; symbols: mix, check_sdsa_indexer_loaded, skip_indexer_weights，涉及 `mix, check_sdsa_indexer_loaded, skip_indexer_weights`。
- 代码 diff 细节:
  - `tests/models/nemotron_shortcut/test_video_processing.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: processor, process, test_t1_timestamps_survive_cache, test_loader_labels_and_frame_cap
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +130/-95 (225 lines); hunks: -11,9 +11,11; -69,6 +71,9; symbols: resize_video_frame, get_video_temporal_patch_size, training_video_frame_times, NemotronShortcutVideoBackend
  - `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +15/-0 (15 lines); hunks: -28,6 +28,19; -48,6 +61,8 @@ def run(path, index_topk, **kwargs) -> tuple[list, dict]:; symbols: refit_weight_buckets, run
  - `vllm/models/nemotron_shortcut/nvidia/model.py` modified +5/-0 (5 lines); hunks: -576,6 +576,8 @@ def mix(self, *projections: torch.Tensor) -> torch.Tensor:; -586,6 +588,9 @@ def check_sdsa_indexer_loaded(model: nn.Module, loaded: set[...; symbols: mix, check_sdsa_indexer_loaded, skip_indexer_weights
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/nemotron_shortcut/test_video_processing.py` added +274/-0; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +15/-0
  - runtime: `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +130/-95; `vllm/models/nemotron_shortcut/nvidia/model.py` modified +5/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/nemotron_shortcut/test_video_processing.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #62891 - [MyPy][9/N] Parent rollups and enable `tests/`

- 链接: https://github.com/vllm-project/vllm/pull/62891
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` 等 6 个文件；关联提交 `deeb0ad9511b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 93 个文件，+433/-348，可读 patch 2703 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +12/-5 (17 lines); hunks: -125,7 +125,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; -136,7 +136,9 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; symbols: __init__, check, test_decode_cudagraph_replays_changed_metadata，涉及 `__init__, check, test_decode_cudagraph_replays_changed_metadata`；`tests/models/nemotron_shortcut/test_video_processing.py` modified +3/-1 (4 lines); hunks: -1,6 +1,8; -209,7 +211,7 @@ def test_video_resize_is_independent_of_checkpoint_image_size(; symbols: test_video_resize_is_independent_of_checkpoint_image_size，涉及 `test_video_resize_is_independent_of_checkpoint_image_size`；`tests/models/nemotron_shortcut/moe/test_selection.py` modified +2/-1 (3 lines); hunks: -100,7 +100,7 @@ def test_mixed_precision_resolves_each_expert_group(monkeypa...; -127,6 +127,7 @@ def test_unquantized_experts_prefer_flashinfer(monkeypatch,...; symbols: test_mixed_precision_resolves_each_expert_group, test_unquantized_experts_prefer_flashinfer，涉及 `test_mixed_precision_resolves_each_expert_group, test_unquantized_experts_prefer_flashinfer`；`tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-1 (2 lines); hunks: -32,7 +32,7 @@ def run(path, pipeline_parallel_size: int) -> list:; symbols: run，涉及 `run`。
- 代码 diff 细节:
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +12/-5 (17 lines); hunks: -125,7 +125,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; -136,7 +136,9 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0)...; symbols: __init__, check, test_decode_cudagraph_replays_changed_metadata
  - `tests/models/nemotron_shortcut/test_video_processing.py` modified +3/-1 (4 lines); hunks: -1,6 +1,8; -209,7 +211,7 @@ def test_video_resize_is_independent_of_checkpoint_image_size(; symbols: test_video_resize_is_independent_of_checkpoint_image_size
  - `tests/models/nemotron_shortcut/moe/test_selection.py` modified +2/-1 (3 lines); hunks: -100,7 +100,7 @@ def test_mixed_precision_resolves_each_expert_group(monkeypa...; -127,6 +127,7 @@ def test_unquantized_experts_prefer_flashinfer(monkeypatch,...; symbols: test_mixed_precision_resolves_each_expert_group, test_unquantized_experts_prefer_flashinfer
  - `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-1 (2 lines); hunks: -32,7 +32,7 @@ def run(path, pipeline_parallel_size: int) -> list:; symbols: run
  - `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +1/-1 (2 lines); hunks: -53,7 +53,7 @@ def run(path, index_topk, **kwargs) -> tuple[list, dict]:; symbols: run
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +12/-5; `tests/models/nemotron_shortcut/test_video_processing.py` modified +3/-1; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +2/-1; `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-1; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +1/-1; `tests/models/nemotron_shortcut/sdsa/test_sdsa_config.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/test_video_processing.py`, `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71285 - [Bugfix][MoE] Support Nemotron Shortcut BF16 without an explicit backend flag

- 链接: https://github.com/vllm-project/vllm/pull/71285
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/nemotron_shortcut/moe/test_selection.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`；关联提交 `169477f50093`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+108/-3，可读 patch 155 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/nemotron_shortcut/test_pp_engine.py` modified +51/-2 (53 lines); hunks: -1,7 +1,6; -73,3 +72,53 @@ def test_pp_matches_one_stage(tmp_path, monkeypatch) -> None:; symbols: test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend，涉及 `test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend`；`tests/models/nemotron_shortcut/moe/test_selection.py` modified +38/-1 (39 lines); hunks: -1,6 +1,6; -13,6 +13,7; symbols: that, test_model_communication_restriction, _moe_config，涉及 `that, test_model_communication_restriction, _moe_config`；`vllm/model_executor/models/config.py` modified +19/-0 (19 lines); hunks: -1366,6 +1366,24 @@ def verify_and_update_model_config(cls, model_config: "Mo...; -1916,6 +1934,7 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_model_config, NemotronShortcutConfig, verify_and_update_config, NemotronHForCausalLMConfig，涉及 `verify_and_update_model_config, NemotronShortcutConfig, verify_and_update_config`。
- 代码 diff 细节:
  - `tests/models/nemotron_shortcut/test_pp_engine.py` modified +51/-2 (53 lines); hunks: -1,7 +1,6; -73,3 +72,53 @@ def test_pp_matches_one_stage(tmp_path, monkeypatch) -> None:; symbols: test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend
  - `tests/models/nemotron_shortcut/moe/test_selection.py` modified +38/-1 (39 lines); hunks: -1,6 +1,6; -13,6 +13,7; symbols: that, test_model_communication_restriction, _moe_config
  - `vllm/model_executor/models/config.py` modified +19/-0 (19 lines); hunks: -1366,6 +1366,24 @@ def verify_and_update_model_config(cls, model_config: "Mo...; -1916,6 +1934,7 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_model_config, NemotronShortcutConfig, verify_and_update_config, NemotronHForCausalLMConfig
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/nemotron_shortcut/test_pp_engine.py` modified +51/-2; `tests/models/nemotron_shortcut/moe/test_selection.py` modified +38/-1
  - runtime: `vllm/model_executor/models/config.py` modified +19/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/moe/test_selection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71333 - [Model] Nemotron Shortcut: support batch-sharded sampling

- 链接: https://github.com/vllm-project/vllm/pull/71333
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`；关联提交 `739290e9bef2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+6/-0，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/nemotron_shortcut/nvidia/model.py` modified +3/-0 (3 lines); hunks: -799,6 +799,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, get_mamba_state_dtype_from_config，涉及 `forward, compute_logits, compute_logits_local`；`vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-0 (3 lines); hunks: -1149,6 +1149,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, load_weights，涉及 `forward, compute_logits, compute_logits_local`。
- 代码 diff 细节:
  - `vllm/models/nemotron_shortcut/nvidia/model.py` modified +3/-0 (3 lines); hunks: -799,6 +799,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, get_mamba_state_dtype_from_config
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-0 (3 lines); hunks: -1149,6 +1149,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, load_weights
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/nemotron_shortcut/nvidia/model.py` modified +3/-0; `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `vllm/models/nemotron_shortcut/nvidia/model.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #71276 - [Feature][Nemotron Shortcut] Long-context BF16 serving: bounded SDSA workspaces and SDSA decode context parallelism

- 链接: https://github.com/vllm-project/vllm/pull/71276
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` 等 7 个文件；关联提交 `800c5749fe49`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+2171/-93，可读 patch 2657 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` added +728/-0 (728 lines); hunks: -0,0 +1,728; symbols: dcp_local_lengths, _order_keys, _threshold_bin, _tie_share，涉及 `dcp_local_lengths, _order_keys, _threshold_bin`；`tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` added +548/-0 (548 lines); hunks: -0,0 +1,548; symbols: tp_group, Ranks, __init__, _wait，涉及 `tp_group, Ranks, __init__`；`vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +435/-26 (461 lines); hunks: -10,8 +10,20; -55,6 +67,9; symbols: SdsaIndexerBackend, build, DcpRound, SdsaIndexerMetadata，涉及 `SdsaIndexerBackend, build, DcpRound`；`vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +205/-24 (229 lines); hunks: -15,18 +15,29; -35,6 +46,7; symbols: SdsaIndexerCache, get_attn_backend, __init__, select，涉及 `SdsaIndexerCache, get_attn_backend, __init__`。
- 代码 diff 细节:
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` added +728/-0 (728 lines); hunks: -0,0 +1,728; symbols: dcp_local_lengths, _order_keys, _threshold_bin, _tie_share
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` added +548/-0 (548 lines); hunks: -0,0 +1,548; symbols: tp_group, Ranks, __init__, _wait
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +435/-26 (461 lines); hunks: -10,8 +10,20; -55,6 +67,9; symbols: SdsaIndexerBackend, build, DcpRound, SdsaIndexerMetadata
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +205/-24 (229 lines); hunks: -15,18 +15,29; -35,6 +46,7; symbols: SdsaIndexerCache, get_attn_backend, __init__, select
  - `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +142/-18 (160 lines); hunks: -26,6 +26,40; -44,6 +78,7 @@ def refit_weight_buckets(model: torch.nn.Module) -> None:; symbols: save_tiny_checkpoint, refit_weight_buckets, run
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/dcp.py` added +728/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +435/-26; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +205/-24; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +52/-23
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` added +548/-0; `tests/models/nemotron_shortcut/test_sdsa_engine.py` modified +142/-18; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +61/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71316 - [Bugfix][Model] Nemotron Shortcut: remove GPU syncs from ragged MTP verify in GDP

- 状态/时间: merged / 2026-12-04T04:43:06Z
- 人工通读全部 2 个文件的改动，+77/−5，完整 diff 共 129 行。[上游 PR](https://github.com/vllm-project/vllm/pull/71316)

受预算裁剪后，同一批 MTP 验证请求的草稿数可能不同。GDP 要把变长行整理成矩形状态槽位，原实现会触发设备到主机同步，导致 CUDA Graph 捕获失败。

NemotronShortcutGDPMixer._spec_branch 为两处 repeat_interleave 显式传入调度器提供的 num_spec_decode_tokens 作为 output_size，再用 index_fill_ 将有效索引对应的掩码清零，让标量随 kernel 参数传入。填充槽位保留 -1，避免写回状态。 [固定版本源码](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/models/nemotron_shortcut/nvidia/gdp.py#L629)

```python
padded.index_fill_(0, dst, False)
```

改动涉及 gdp.py 和 tests/models/nemotron_shortcut/test_gdp_kernels.py。测试使用 (3, 1, 0, 3) 及 (0, 0) 两组草稿数，在 eager 模式遇到同步即报错，并以零容差逐项比较图回放与 eager 的输出、卷积状态和 SSM 状态。

### PR #71555 - [Feature][Model] Add ordered Nemotron Shortcut expert sums

- 状态/时间: merged / 2026-12-07T09:09:12Z
- 已逐行审阅四个变更文件的完整 diff，共 240 行，+81/−25。[vLLM PR #71555](https://github.com/vllm-project/vllm/pull/71555)

Nemotron Shortcut 的 GDN attention 限制了全局 batch invariance。使用 `--additional-config '{"nemotron_mxfp8_ordered_finalize":true}'` 可单独固定 top-k 专家输出的求和顺序。`nvidia/moe/config.py` 将该选项解析为布尔值，默认关闭。`moe/experts.py` 在显式开启时要求使用 FlashInfer CuTe DSL 后端，`moe/flashinfer.py` 检查 FlashInfer 是否接受下列两个参数。全局 batch-invariant 设置也可选用这条专家路径。[固定版本实现](https://github.com/vllm-project/vllm/blob/4064369ebcca527d8a38bffc38090d50cd81561b/vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py#L365-L377)

```python
options.update(use_fused_finalize=False, swap_ab=True)
```

`tests/models/nemotron_shortcut/moe/test_kernels.py` 将默认、显式有序、全局 batch-invariant 三种模式与量化参考实现对比。对后两种模式，重复执行、倒序重排以及单行输入均需得到逐位相同的专家输出。验证范围是这次专家归约。PR 作者在四张 GB300 上以 TP4+EP 实测，并发 1、8、32 时，开启有序求和后的输出吞吐分别下降 2.3%、5.4%、9.7%。

### PR #71546 - [Bugfix][Model] Allow bucketed Nemotron Shortcut sparse refits

- 状态/时间: merged / 2026-12-07T10:18:45Z
- 已逐行审阅两个变更文件的完整 diff，共 84 行，+28/−13。[vLLM PR #71546](https://github.com/vllm-project/vllm/pull/71546)

以 dummy 权重启动后，包含 layer norm 的权重分桶可能先于 indexer 分桶到达，触发 SDSA 对完整 checkpoint 的检查。`vllm/models/nemotron_shortcut/nvidia/model.py` 的 `load_nemotron_shortcut_weights` 对普通首次加载仍检查稀疏模型的 indexer。`check_sdsa_indexer_loaded` 在 reload 会话中放行部分权重；普通加载验证过 indexer 后，后续分桶可复用该状态。[固定版本 loader](https://github.com/vllm-project/vllm/blob/4064369ebcca527d8a38bffc38090d50cd81561b/vllm/models/nemotron_shortcut/nvidia/model.py#L578-L593)

```python
if weight_update_active() or getattr(model, "_sdsa_indexer_validated", False):
    return
```

`tests/models/nemotron_shortcut/test_sdsa_engine.py` 在各 worker 上分别覆盖两种顺序。在 `start_reload` 与 `finish_reload` 之间依次传入 norm、indexer、空桶；会话外依次传入 indexer、norm、空桶。两次都核对返回的参数名和权重精确值。上游 GB300 的 TP2+MTP 验证使用了回移补丁的旧版原生运行时。

### PR #71540 - [Bugfix][Model] Track Nemotron Shortcut expert refits

- 状态/时间: merged / 2026-12-07T11:23:17Z

checkpoint 把各专家的上投影和下投影分别打包。MoE loader 按专家拆开张量，逐层重载则在每个目标参数上临时注册 loader，记录已收到的分片。旧代码直接调用 routed-experts 模块的 loader，绕过了重载记录。修改后每个专家分片都经过目标参数上的回调。[权重加载入口](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/models/nemotron_shortcut/nvidia/moe/layer.py#L213-L249) · [逐层重载回调](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/model_executor/model_loader/reload/layerwise.py#L151-L164)。

```python
for expert_id, expert_weight in enumerate(weight):
    param.weight_loader(
```

回归测试对同一份打包权重分别做冷加载和逐层重载，完成重载后以零容差逐参数对照。作者在 GB300 上观察到旧版失败张量的 1,024 个元素全部不匹配，修改后两种加载方式都通过。此处检查权重内容，下一张卡另查 CUDA Graph 捕获的 scale 地址。[完整 diff，共 2 个文件、51 行，+16/−2](https://github.com/vllm-project/vllm/pull/71540/files) · [上游实测](https://github.com/vllm-project/vllm/pull/71540)。

### PR #71541 - [Bugfix][Model] Preserve Nemotron Shortcut MXFP8 scale addresses

- 状态/时间: merged / 2026-12-07T11:23:28Z

CUDA Graph 捕获的是 MMA 布局下 MXFP8 scale 的地址。重载时若直接替换张量，即便 checkpoint 的行主序 scale 加载正确，graph replay 仍会读取旧值。FlashInfer 专家核转换两份 scale 后，在形状、dtype、设备一致时回填原存储，每个专家使用的常量 alpha 也只分配一次。改变几何形状时仍可能重新分配。[加载后处理](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/models/nemotron_shortcut/nvidia/moe/flashinfer.py#L245-L269) · [存储复用条件](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/model_executor/utils.py#L297-L312)。

```python
refill_derived(self, "_w1_sf", w1_sf)
refill_derived(self, "_w2_sf", w2_sf)
```

kernel 测试先捕获读取两个原 scale 的操作，再连续写入两组不同的 checkpoint 值。每次后处理后重放，检查读取值和 alpha 对象身份。作者在 GB300 上报告旧版四个用例均读到过期 scale，修改后四个通过。[完整 diff，共 2 个文件、71 行，+26/−6](https://github.com/vllm-project/vllm/pull/71541/files) · [上游测试环境和结果](https://github.com/vllm-project/vllm/pull/71541)。

### PR #72213 - [Spec Decode][Nemotron Shortcut] Reuse SDSA indices across MTP drafts

- 状态/时间: merged / 2026-12-07T16:02:06Z

原先每个 MTP 草稿步都执行 SDSA 的索引投影和选键。启用 `index_share_for_mtp_iteration` 后，第一步在 prefill 合并索引或转换页号前保存逻辑键位置，后续草稿步复用最后一个 query 的选择，直到目标模型再次验证。注意力仍会计算并写入本步的 K/V。开启这一模式时，DCP 大于一会在启动阶段被拒绝。

```python
slot = tl.argmin(keys, 0, tie_break_left=True)
tl.store(indices + slot, position)
```

启用补入草稿键后，新因果位置优先填入 −1 空位，满时替换最小逻辑位置；已存在的键保留原位。已审阅 model.py 的投影分支、MTP 配置、prefill.py 的逻辑 top-k 保存，以及 attention.py 的更新。后端测试覆盖融合与非融合 prefill 及不等长 query，整模测试比较关闭共享、冻结选择、补入新键三种模式。上游 SPEED Bench 按数据子集报告接受长度，条件为 DL7、k=2048、温度 1、并发 32。CPU 配置测试与前序 PR 的 GPU 数据来自不同修订。[完整 diff，共 752 行，七个文件，+463/−18](https://github.com/vllm-project/vllm/pull/72213/files) · [选择与 KV 更新](https://github.com/vllm-project/vllm/blob/ea1e6f65f2fec8acafa150f4bea697fbee75bb61/vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py#L83-L191) · [上游测量](https://github.com/vllm-project/vllm/pull/72213)。

### PR #71846 - [Misc] Raise the minimum Transformers version to 5.18.0

- 状态/时间: merged / 2026-12-08T01:03:45Z

Transformers 最低版本升至 5.18，模型配置约定随之调整，其中包括 indexed_attention 层类型。启动行为变更时，先在实际安装版本与检查点上验证稀疏层及 MTP 配置解析，再检查内核。该依赖变化影响多个家族。

`SPARSE_ATTENTION = "indexed_attention"` · [改动源码: `vllm/models/hy_v4_flash/configs.py`](https://github.com/vllm-project/vllm/blob/bc6b89ad68217d7efa9e9a59631aebc1a04464a5/vllm/models/hy_v4_flash/configs.py) · [完整补丁 647 行，28 个文件，+38/−148](https://github.com/vllm-project/vllm/pull/71846/files)

### PR #72514 - [Bugfix][Model] SDSA: fix the MTP head's union prefill masks

- 链接: https://github.com/vllm-project/vllm/pull/72514
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py`, `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py`；关联提交 `4b4f92cb994d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+51/-23，可读 patch 238 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +30/-5 (35 lines); hunks: -97,7 +97,9 @@ class SdsaFixture:; -110,7 +112,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0,...; symbols: SdsaFixture, __init__, selected_positions，涉及 `SdsaFixture, __init__, selected_positions`；`vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +12/-4 (16 lines); hunks: -201,6 +201,15 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; -238,9 +247,6 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; symbols: __init__, build, _build_dcp，涉及 `__init__, build, _build_dcp`；`vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +4/-10 (14 lines); hunks: -224,13 +224,12 @@ def _split_at_indexer(vllm_config) -> None:; -243,15 +242,13 @@ def allocate_sdsa_buffers(vllm_config: VllmConfig, top_k:...; symbols: _split_at_indexer, SdsaBuffers, allocate_sdsa_buffers, __init__，涉及 `_split_at_indexer, SdsaBuffers, allocate_sdsa_buffers`；`vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +3/-2 (5 lines); hunks: -742,12 +742,14 @@ def __init__(; -861,7 +863,6 @@ def run(; symbols: __init__, run，涉及 `__init__, run`。
- 代码 diff 细节:
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +30/-5 (35 lines); hunks: -97,7 +97,9 @@ class SdsaFixture:; -110,7 +112,7 @@ def __init__(self, config, sdsa_config=NVFP4_KEYS, slack=0,...; symbols: SdsaFixture, __init__, selected_positions
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +12/-4 (16 lines); hunks: -201,6 +201,15 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; -238,9 +247,6 @@ def __init__(self, *args, block_table_width: int, **kwargs)...; symbols: __init__, build, _build_dcp
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +4/-10 (14 lines); hunks: -224,13 +224,12 @@ def _split_at_indexer(vllm_config) -> None:; -243,15 +242,13 @@ def allocate_sdsa_buffers(vllm_config: VllmConfig, top_k:...; symbols: _split_at_indexer, SdsaBuffers, allocate_sdsa_buffers, __init__
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +3/-2 (5 lines); hunks: -742,12 +742,14 @@ def __init__(; -861,7 +863,6 @@ def run(; symbols: __init__, run
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` modified +2/-2 (4 lines); hunks: -424,8 +424,8 @@ def select_all(fixtures: list[DcpRankFixture]) -> None:; symbols: select_all
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +30/-5; `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py` modified +2/-2
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +12/-4; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +4/-10; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +3/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #69772 - [Model] Nemotron Shortcut: EVS video token pruning for frames and tubelets

- 链接: https://github.com/vllm-project/vllm/pull/69772
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/nemotron_shortcut/test_video_processing.py`, `vllm/models/nemotron_shortcut/nvidia/vision.py`；关联提交 `ef3d77311ce0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+442/-48，可读 patch 682 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +274/-41 (315 lines); hunks: -8,9 +8,12; -31,6 +34,7; symbols: video_prompt_token_ids, profile_video_num_frames, _TimedVideoProcessorItems, get_max_video_frames，涉及 `video_prompt_token_ids, profile_video_num_frames, _TimedVideoProcessorItems`；`tests/models/nemotron_shortcut/test_video_processing.py` modified +144/-1 (145 lines); hunks: -1,6 +1,8; -18,6 +20,8; symbols: processor, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget, test_video_accepts_channels_first_tensors，涉及 `processor, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget, test_video_accepts_channels_first_tensors`。
- 代码 diff 细节:
  - `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +274/-41 (315 lines); hunks: -8,9 +8,12; -31,6 +34,7; symbols: video_prompt_token_ids, profile_video_num_frames, _TimedVideoProcessorItems, get_max_video_frames
  - `tests/models/nemotron_shortcut/test_video_processing.py` modified +144/-1 (145 lines); hunks: -1,6 +1,8; -18,6 +20,8; symbols: processor, test_video_aspect_ratio_cannot_exceed_profiled_patch_budget, test_video_accepts_channels_first_tensors
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/nemotron_shortcut/nvidia/vision.py` modified +274/-41
  - tests: `tests/models/nemotron_shortcut/test_video_processing.py` modified +144/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/nemotron_shortcut/test_video_processing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #72653 - [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups)

- 链接: https://github.com/vllm-project/vllm/pull/72653
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/nemotron_shortcut/nvidia/moe/experts.py`；关联提交 `0b7e4fefc40b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 54 个文件，+142/-850，可读 patch 2098 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +1/-3 (4 lines); hunks: -701,9 +701,7 @@ def _get_quant_method(; symbols: _get_quant_method，涉及 `_get_quant_method`。
- 代码 diff 细节:
  - `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +1/-3 (4 lines); hunks: -701,9 +701,7 @@ def _get_quant_method(; symbols: _get_quant_method
- 关键代码摘录:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/moe/experts.py
@@ -701,9 +701,7 @@ def _get_quant_method(
-            return NemotronShortcutModelOptNvFp4MoEMethod(
-                cast(ModelOptNvFp4Config, quant_config), moe_config
-            )
+            return NemotronShortcutModelOptNvFp4MoEMethod(quant_config, moe_config)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/nemotron_shortcut/nvidia/moe/experts.py` modified +1/-3
- 验证与风险: runtime 路径改动集中在 `vllm/models/nemotron_shortcut/nvidia/moe/experts.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #71062 - [Perf][Model] Nemotron Shortcut SDSA: block-outer KV cache

- 链接: https://github.com/vllm-project/vllm/pull/71062
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_dcp.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`, `tests/models/nemotron_shortcut/test_sdsa_engine.py` 等 13 个文件；关联提交 `b54e0cc4423e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+734/-217，可读 patch 1602 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: vllm_config, default_layout, test_refuses_pp, core_spec，涉及 `vllm_config, default_layout, test_refuses_pp`；`vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +146/-37 (183 lines); hunks: -38,6 +38,11; -55,6 +60,9; symbols: SdsaIndexerBackend, get_supported_kernel_block_sizes, supports_device_cpu_query_lens_mismatch, supported_kv_cache_layouts，涉及 `SdsaIndexerBackend, get_supported_kernel_block_sizes, supports_device_cpu_query_lens_mismatch`；`tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +147/-32 (179 lines); hunks: -4,9 +4,10; -28,6 +29,8; symbols: worker_config, __init__, split_inputs, write_cached_keys，涉及 `worker_config, __init__, split_inputs`；`vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` added +134/-0 (134 lines); hunks: -0,0 +1,134; symbols: SelfAddressed, uses_slot_mapping, from_spec, SdsaCoreSpec，涉及 `SelfAddressed, uses_slot_mapping, from_spec`。
- 代码 diff 细节:
  - `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: vllm_config, default_layout, test_refuses_pp, core_spec
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +146/-37 (183 lines); hunks: -38,6 +38,11; -55,6 +60,9; symbols: SdsaIndexerBackend, get_supported_kernel_block_sizes, supports_device_cpu_query_lens_mismatch, supported_kv_cache_layouts
  - `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +147/-32 (179 lines); hunks: -4,9 +4,10; -28,6 +29,8; symbols: worker_config, __init__, split_inputs, write_cached_keys
  - `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` added +134/-0 (134 lines); hunks: -0,0 +1,134; symbols: SelfAddressed, uses_slot_mapping, from_spec, SdsaCoreSpec
  - `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-55 (56 lines); hunks: -1,16 +1,14; -22,58 +20,6; symbols: run, test_pp_matches_one_stage, test_auto_ep_matches_explicit_backend
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/nemotron_shortcut/sdsa/test_block_outer.py` added +212/-0; `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py` modified +147/-32; `tests/models/nemotron_shortcut/test_pp_engine.py` modified +1/-55
  - runtime: `vllm/models/nemotron_shortcut/nvidia/sdsa/backend.py` modified +146/-37; `vllm/models/nemotron_shortcut/nvidia/sdsa/sdsa_cache.py` added +134/-0; `vllm/models/nemotron_shortcut/nvidia/sdsa/prefill.py` modified +24/-11; `vllm/models/nemotron_shortcut/nvidia/model.py` modified +25/-3; `vllm/models/nemotron_shortcut/nvidia/sdsa/attention.py` modified +18/-10
- 验证与风险: 选中的变更文件包含测试 `tests/models/nemotron_shortcut/sdsa/test_block_outer.py`, `tests/models/nemotron_shortcut/sdsa/test_sdsa_backend.py`, `tests/models/nemotron_shortcut/test_pp_engine.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52962 - [Mamba] Add INT8/FP8 Mamba2 SSM cache dtypes for FlashInfer ReplaySSM

- 链接: https://github.com/vllm-project/vllm/pull/52962
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/nemotron_shortcut/nvidia/gdp.py`；关联提交 `07973b48b581`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+948/-98，可读 patch 1767 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +2/-2 (4 lines); hunks: -16,7 +16,7; -45,7 +45,7; symbols: gdp_state_dtype，涉及 `gdp_state_dtype`。
- 代码 diff 细节:
  - `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +2/-2 (4 lines); hunks: -16,7 +16,7; -45,7 +45,7; symbols: gdp_state_dtype
- 关键代码摘录:

```diff
diff -- vllm/models/nemotron_shortcut/nvidia/gdp.py
@@ -16,7 +16,7 @@
-from vllm.config.cache import MambaDType
+from vllm.config.cache import MambaDType, MambaSSMDType
@@ -45,7 +45,7 @@
-    mamba_ssm_cache_dtype: MambaDType = "auto",
+    mamba_ssm_cache_dtype: MambaSSMDType = "auto",
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/nemotron_shortcut/nvidia/gdp.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/models/nemotron_shortcut/nvidia/gdp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
