# vLLM Unlimited-OCR / Unlimited-OCR v2 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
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

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 26
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 27
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #46564 - [Model] Support Unlimited OCR

- 链接: https://github.com/vllm-project/vllm/pull/46564
- 状态/时间: merged / 2026-06-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/unlimited_ocr.py`, `vllm/transformers_utils/configs/unlimited_ocr.py`, `vllm/transformers_utils/processors/unlimited_ocr.py`；关联提交 `c6741b2ad48a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+1083/-48，可读 patch 1655 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr.py` added +250/-0 (250 lines); hunks: -0,0 +1,250; symbols: UnlimitedOCRProcessingInfo, get_hf_config, get_hf_processor, get_num_image_tokens，涉及 `UnlimitedOCRProcessingInfo, get_hf_config, get_hf_processor`；`vllm/transformers_utils/processors/unlimited_ocr.py` added +46/-0 (46 lines); hunks: -0,0 +1,46; symbols: UnlimitedOCRProcessor, tokenize_with_images，涉及 `UnlimitedOCRProcessor, tokenize_with_images`；`vllm/transformers_utils/configs/unlimited_ocr.py` added +35/-0 (35 lines); hunks: -0,0 +1,35; symbols: UnlimitedOCRConfig, __init__，涉及 `UnlimitedOCRConfig, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr.py` added +250/-0 (250 lines); hunks: -0,0 +1,250; symbols: UnlimitedOCRProcessingInfo, get_hf_config, get_hf_processor, get_num_image_tokens
  - `vllm/transformers_utils/processors/unlimited_ocr.py` added +46/-0 (46 lines); hunks: -0,0 +1,46; symbols: UnlimitedOCRProcessor, tokenize_with_images
  - `vllm/transformers_utils/configs/unlimited_ocr.py` added +35/-0 (35 lines); hunks: -0,0 +1,35; symbols: UnlimitedOCRConfig, __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` added +250/-0; `vllm/transformers_utils/processors/unlimited_ocr.py` added +46/-0; `vllm/transformers_utils/configs/unlimited_ocr.py` added +35/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/unlimited_ocr.py`, `vllm/transformers_utils/processors/unlimited_ocr.py`, `vllm/transformers_utils/configs/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47102 - Add Triton Backend for Unlimited-OCR R-SWA

- 链接: https://github.com/vllm-project/vllm/pull/47102
- 状态/时间: merged / 2026-07-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `1f486d96a173`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+68/-17，可读 patch 218 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr.py` modified +5/-9 (14 lines); hunks: -21,15 +21,11。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +5/-9 (14 lines); hunks: -21,15 +21,11
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +5/-9
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53275 - [MM] Simplify _apply_hf_processor_main

- 链接: https://github.com/vllm-project/vllm/pull/53275
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `0b19ebcacd0e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 90 个文件，+1810/-1668，可读 patch 5614 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -225,7 +225,7 @@ def _cached_apply_hf_processor(; symbols: _cached_apply_hf_processor，涉及 `_cached_apply_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -225,7 +225,7 @@ def _cached_apply_hf_processor(; symbols: _cached_apply_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -225,7 +225,7 @@ def _cached_apply_hf_processor(
-    ) -> tuple[list[int], MultiModalProcessingInfo, bool]:
+    ) -> MultiModalProcessingInfo:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53610 - [MM] Further cleanup _apply_hf_processor_main

- 链接: https://github.com/vllm-project/vllm/pull/53610
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `0b9e018fb941`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 74 个文件，+1056/-1331，可读 patch 4358 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -75,7 +75,7; -225,7 +225,7 @@ def _cached_apply_hf_processor(; symbols: _cached_apply_hf_processor，涉及 `_cached_apply_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -75,7 +75,7; -225,7 +225,7 @@ def _cached_apply_hf_processor(; symbols: _cached_apply_hf_processor
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -75,7 +75,7 @@
-from vllm.multimodal.processing.processor import MultiModalProcessingInfo
+from vllm.multimodal.processing.processor import MultiModalProcessingResult
@@ -225,7 +225,7 @@ def _cached_apply_hf_processor(
-    ) -> MultiModalProcessingInfo:
+    ) -> MultiModalProcessingResult:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #58239 - [Mypy] Fix mypy typing for Ultravox and Unlimited-OCR models

- 链接: https://github.com/vllm-project/vllm/pull/58239
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `b9e2903b8936`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+36/-27，可读 patch 186 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr.py` modified +1/-0 (1 lines); hunks: -199,6 +199,7 @@ def get_replacement_unlimited_ocr(item_idx: int):; symbols: get_replacement_unlimited_ocr，涉及 `get_replacement_unlimited_ocr`。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +1/-0 (1 lines); hunks: -199,6 +199,7 @@ def get_replacement_unlimited_ocr(item_idx: int):; symbols: get_replacement_unlimited_ocr
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -199,6 +199,7 @@ def get_replacement_unlimited_ocr(item_idx: int):
+                assert isinstance(images, ImageProcessorItems)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #61302 - [Doc] Host model recipes in recipes/

- 链接: https://github.com/vllm-project/vllm/pull/61302
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/baidu/Unlimited-OCR.yaml`；关联提交 `b51564864122`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 193 个文件，+44859/-6，可读 patch 45089 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/baidu/Unlimited-OCR.yaml` added +147/-0 (147 lines); hunks: -0,0 +1,147。
- 代码 diff 细节:
  - `recipes/models/baidu/Unlimited-OCR.yaml` added +147/-0 (147 lines); hunks: -0,0 +1,147
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `recipes/models/baidu/Unlimited-OCR.yaml` added +147/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/baidu/Unlimited-OCR.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #61946 - [Bugfix][Model] Fix maximum image token profiling for Unlimited-OCR

- 链接: https://github.com/vllm-project/vllm/pull/61946
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `ded32c3ba7dd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+34/-4，可读 patch 46 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_unlimited_ocr.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: test_profiling_tokens_cover_all_crop_grids，涉及 `test_profiling_tokens_cover_all_crop_grids`；`vllm/model_executor/models/unlimited_ocr.py` modified +2/-4 (6 lines); hunks: -162,10 +162,8 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor，涉及 `get_num_image_tokens, get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: test_profiling_tokens_cover_all_crop_grids
  - `vllm/model_executor/models/unlimited_ocr.py` modified +2/-4 (6 lines); hunks: -162,10 +162,8 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` added +32/-0
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +2/-4
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #63120 - [Bugfix] Fix DeepSeek-VL2 cache identity across cropping modes

- 链接: https://github.com/vllm-project/vllm/pull/63120
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `23f546eee016`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+299/-2，可读 patch 397 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +75/-0 (75 lines); hunks: -2,8 +2,14; -30,3 +36,72 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts, test_image_cache_identity_without_cropping，涉及 `test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts, test_image_cache_identity_without_cropping`；`vllm/model_executor/models/unlimited_ocr.py` modified +23/-1 (24 lines); hunks: -64,7 +64,9; -186,6 +188,9 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_replacement_unlimited_ocr, _get_mm_hashes, _cached_apply_hf_processor，涉及 `_get_prompt_updates, get_replacement_unlimited_ocr, _get_mm_hashes`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +75/-0 (75 lines); hunks: -2,8 +2,14; -30,3 +36,72 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts, test_image_cache_identity_without_cropping
  - `vllm/model_executor/models/unlimited_ocr.py` modified +23/-1 (24 lines); hunks: -64,7 +64,9; -186,6 +188,9 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, get_replacement_unlimited_ocr, _get_mm_hashes, _cached_apply_hf_processor
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +75/-0
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +23/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64342 - [CI] Fix mypy multimodels tests folder

- 链接: https://github.com/vllm-project/vllm/pull/64342
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_unlimited_ocr.py`；关联提交 `83bae4923f65`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 58 个文件，+319/-159，可读 patch 1677 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +3/-0 (3 lines); hunks: -6,6 +6,7; -24,6 +25,7 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts，涉及 `test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts`；`vllm/config/multimodal.py` modified +7/-7 (14 lines); hunks: -212,31 +212,31 @@ def _merge_mm_processor_kwargs(; symbols: _merge_mm_processor_kwargs, BaseDummyOptions, VideoDummyOptions, ImageDummyOptions，涉及 `_merge_mm_processor_kwargs, BaseDummyOptions, VideoDummyOptions`；`vllm/model_executor/models/ming_v3_asr.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -441,7 +441,7 @@ def get_speech_to_text_config(; symbols: get_speech_to_text_config, get_generation_prompt，涉及 `get_speech_to_text_config, get_generation_prompt`；`vllm/model_executor/models/interfaces.py` modified +1/-1 (2 lines); hunks: -736,7 +736,7 @@ class SupportsLoRA(Protocol):; symbols: SupportsLoRA，涉及 `SupportsLoRA`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +3/-0 (3 lines); hunks: -6,6 +6,7; -24,6 +25,7 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_profiling_tokens_cover_all_crop_grids, test_image_cache_identity_across_image_counts
  - `vllm/config/multimodal.py` modified +7/-7 (14 lines); hunks: -212,31 +212,31 @@ def _merge_mm_processor_kwargs(; symbols: _merge_mm_processor_kwargs, BaseDummyOptions, VideoDummyOptions, ImageDummyOptions
  - `vllm/model_executor/models/ming_v3_asr.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -441,7 +441,7 @@ def get_speech_to_text_config(; symbols: get_speech_to_text_config, get_generation_prompt
  - `vllm/model_executor/models/interfaces.py` modified +1/-1 (2 lines); hunks: -736,7 +736,7 @@ class SupportsLoRA(Protocol):; symbols: SupportsLoRA
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +3/-0
  - runtime: `vllm/config/multimodal.py` modified +7/-7; `vllm/model_executor/models/ming_v3_asr.py` modified +2/-2; `vllm/model_executor/models/interfaces.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64016 - [Model] Add Unlimited-OCR-2 DASH attention support

- 链接: https://github.com/vllm-project/vllm/pull/64016
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`, `tests/v1/logits_processors/test_unlimited_ocr2_page_guard.py`, `vllm/model_executor/models/unlimited_ocr.py` 等 9 个文件；关联提交 `da0b6ac2216e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+4006/-35，可读 patch 4359 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr2.py` added +341/-0 (341 lines); hunks: -0,0 +1,341; symbols: _force_token, PageCountGuard, __init__, seed_expected_pages，涉及 `_force_token, PageCountGuard, __init__`；`tests/models/multimodal/generation/test_unlimited_ocr.py` added +337/-0 (337 lines); hunks: -0,0 +1,337; symbols: _attention_class_names, _dash_backends, _prefill_graph_segments, test_unlimited_ocr2_batched_pages，涉及 `_attention_class_names, _dash_backends, _prefill_graph_segments`；`vllm/model_executor/models/unlimited_ocr.py` modified +221/-10 (231 lines); hunks: -1,6 +1,8; -61,10 +63,26; symbols: UnlimitedOCRProcessingInfo, get_hf_config, _get_max_crops, get_hf_processor，涉及 `UnlimitedOCRProcessingInfo, get_hf_config, _get_max_crops`；`tests/models/multimodal/processing/test_unlimited_ocr.py` modified +194/-10 (204 lines); hunks: -13,18 +13,59; -40,11 +81,14 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_v2_output_window_reaches_runtime_config, test_v2_dummy_layers_preserve_dash_configuration, test_v2_base_mode_preserves_page_aspect_ratio, test_profiling_tokens_cover_all_crop_grids，涉及 `test_v2_output_window_reaches_runtime_config, test_v2_dummy_layers_preserve_dash_configuration, test_v2_base_mode_preserves_page_aspect_ratio`。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr2.py` added +341/-0 (341 lines); hunks: -0,0 +1,341; symbols: _force_token, PageCountGuard, __init__, seed_expected_pages
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` added +337/-0 (337 lines); hunks: -0,0 +1,337; symbols: _attention_class_names, _dash_backends, _prefill_graph_segments, test_unlimited_ocr2_batched_pages
  - `vllm/model_executor/models/unlimited_ocr.py` modified +221/-10 (231 lines); hunks: -1,6 +1,8; -61,10 +63,26; symbols: UnlimitedOCRProcessingInfo, get_hf_config, _get_max_crops, get_hf_processor
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +194/-10 (204 lines); hunks: -13,18 +13,59; -40,11 +81,14 @@ def test_profiling_tokens_cover_all_crop_grids():; symbols: test_v2_output_window_reaches_runtime_config, test_v2_dummy_layers_preserve_dash_configuration, test_v2_base_mode_preserves_page_aspect_ratio, test_profiling_tokens_cover_all_crop_grids
  - `vllm/transformers_utils/processors/unlimited_ocr.py` modified +13/-2 (15 lines); hunks: -1,8 +1,8; -44,3 +44,14 @@ def tokenize_with_images(; symbols: tokenize_with_images, UnlimitedOCR2Processor, _prepare_global_view
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr2.py` added +341/-0; `vllm/model_executor/models/unlimited_ocr.py` modified +221/-10; `vllm/transformers_utils/processors/unlimited_ocr.py` modified +13/-2; `vllm/transformers_utils/configs/unlimited_ocr.py` modified +3/-0
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` added +337/-0; `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +194/-10; `tests/v1/attention/test_unlimited_ocr2.py` added +762/-0; `tests/v1/logits_processors/test_unlimited_ocr2_page_guard.py` added +415/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`, `tests/v1/logits_processors/test_unlimited_ocr2_page_guard.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66046 - [ROCm][CI] Skip the unlimited OCR tests until the ROCm CK OCR2 DASH updates land

- 链接: https://github.com/vllm-project/vllm/pull/66046
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`；关联提交 `8af2080e71f7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+20/-0，可读 patch 90 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +6/-0 (6 lines); hunks: -6,6 +6,12; symbols: _attention_class_names，涉及 `_attention_class_names`；`tests/v1/attention/test_unlimited_ocr2.py` modified +14/-0 (14 lines); hunks: -10,6 +10,12; -106,6 +112,7 @@ def test_page_filter_excludes_other_page_remote_values():; symbols: test_page_coordinates_continue_across_prompt_and_response, test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets，涉及 `test_page_coordinates_continue_across_prompt_and_response, test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers`。
- 代码 diff 细节:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +6/-0 (6 lines); hunks: -6,6 +6,12; symbols: _attention_class_names
  - `tests/v1/attention/test_unlimited_ocr2.py` modified +14/-0 (14 lines); hunks: -10,6 +10,12; -106,6 +112,7 @@ def test_page_filter_excludes_other_page_remote_values():; symbols: test_page_coordinates_continue_across_prompt_and_response, test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +6/-0; `tests/v1/attention/test_unlimited_ocr2.py` modified +14/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #63373 - [Core] Remove Model Runner V1

- 链接: https://github.com/vllm-project/vllm/pull/63373
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `aac1b2a4f36e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 435 个文件，+1693/-40769，可读 patch 44400 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +5/-13 (18 lines); hunks: -225,21 +225,13 @@ async def test_v2_async_rendering_rejects_bad_layout_and_p...; symbols: test_v2_async_rendering_rejects_bad_layout_and_preserves_image_cache, test_v2_rejects_unsupported_runtime_before_loading, test_v2_preprocessed_features_validate_page_layout_at_admission，涉及 `test_v2_async_rendering_rejects_bad_layout_and_preserves_image_cache, test_v2_rejects_unsupported_runtime_before_loading, test_v2_preprocessed_features_validate_page_layout_at_admission`；`vllm/model_executor/models/unlimited_ocr.py` modified +0/-11 (11 lines); hunks: -36,15 +36,6; -110,7 +101,6；`tests/models/multimodal/generation/test_unlimited_ocr.py` modified +0/-3 (3 lines); hunks: -62,7 +62,6 @@ def test_unlimited_ocr2_batched_pages(; -213,7 +212,6 @@ def test_unlimited_ocr2_chunked_prefill_under_encoder_pressure(; symbols: test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure, test_unlimited_ocr2_excess_markers_survive_preemption，涉及 `test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure, test_unlimited_ocr2_excess_markers_survive_preemption`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +5/-13 (18 lines); hunks: -225,21 +225,13 @@ async def test_v2_async_rendering_rejects_bad_layout_and_p...; symbols: test_v2_async_rendering_rejects_bad_layout_and_preserves_image_cache, test_v2_rejects_unsupported_runtime_before_loading, test_v2_preprocessed_features_validate_page_layout_at_admission
  - `vllm/model_executor/models/unlimited_ocr.py` modified +0/-11 (11 lines); hunks: -36,15 +36,6; -110,7 +101,6
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +0/-3 (3 lines); hunks: -62,7 +62,6 @@ def test_unlimited_ocr2_batched_pages(; -213,7 +212,6 @@ def test_unlimited_ocr2_chunked_prefill_under_encoder_pressure(; symbols: test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure, test_unlimited_ocr2_excess_markers_survive_preemption
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +5/-13; `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +0/-3
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +0/-11
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/models/multimodal/generation/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- 链接: https://github.com/vllm-project/vllm/pull/65158
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr2.py`, `vllm/transformers_utils/processors/unlimited_ocr.py`；关联提交 `9b9bd049a736`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1847 个文件，+15690/-15306，可读 patch 84674 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr.py` modified +16/-16 (32 lines); hunks: -4,29 +4,29; -39,18 +39,18; symbols: UnlimitedOCRMultiModalProcessor，涉及 `UnlimitedOCRMultiModalProcessor`；`vllm/model_executor/models/unlimited_ocr2.py` modified +12/-12 (24 lines); hunks: -188,18 +188,18 @@ def _page_count_guard_kernel(; -211,10 +211,10 @@ class PageCountGuardLogitsProcessor(LogitsProcessor):; symbols: _page_count_guard_kernel, PageCountGuardLogitsProcessor，涉及 `_page_count_guard_kernel, PageCountGuardLogitsProcessor`；`vllm/transformers_utils/processors/unlimited_ocr.py` modified +3/-3 (6 lines); hunks: -19,11 +19,11 @@ class UnlimitedOCRProcessor(DeepseekOCRProcessor):; symbols: UnlimitedOCRProcessor，涉及 `UnlimitedOCRProcessor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +16/-16 (32 lines); hunks: -4,29 +4,29; -39,18 +39,18; symbols: UnlimitedOCRMultiModalProcessor
  - `vllm/model_executor/models/unlimited_ocr2.py` modified +12/-12 (24 lines); hunks: -188,18 +188,18 @@ def _page_count_guard_kernel(; -211,10 +211,10 @@ class PageCountGuardLogitsProcessor(LogitsProcessor):; symbols: _page_count_guard_kernel, PageCountGuardLogitsProcessor
  - `vllm/transformers_utils/processors/unlimited_ocr.py` modified +3/-3 (6 lines); hunks: -19,11 +19,11 @@ class UnlimitedOCRProcessor(DeepseekOCRProcessor):; symbols: UnlimitedOCRProcessor
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +16/-16; `vllm/model_executor/models/unlimited_ocr2.py` modified +12/-12; `vllm/transformers_utils/processors/unlimited_ocr.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr2.py`, `vllm/transformers_utils/processors/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/baidu/Unlimited-OCR.yaml`, `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`, `tests/v1/logits_processors/test_unlimited_ocr2_page_guard.py` 等 10 个文件；关联提交 `1bd28e713bb9`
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

### PR #66994 - [CI][Multimodal] Run the Unlimited-OCR-2 preemption test batch-invariant

- 链接: https://github.com/vllm-project/vllm/pull/66994
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_unlimited_ocr.py`；关联提交 `f5f451f7d83b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-0 (2 lines); hunks: -265,6 +265,8 @@ def test_unlimited_ocr2_excess_markers_survive_preemption(; symbols: test_unlimited_ocr2_excess_markers_survive_preemption，涉及 `test_unlimited_ocr2_excess_markers_survive_preemption`。
- 代码 diff 细节:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-0 (2 lines); hunks: -265,6 +265,8 @@ def test_unlimited_ocr2_excess_markers_survive_preemption(; symbols: test_unlimited_ocr2_excess_markers_survive_preemption
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/generation/test_unlimited_ocr.py
@@ -265,6 +265,8 @@ def test_unlimited_ocr2_excess_markers_survive_preemption(
+    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
+    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/generation/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66495 - [Bugfix][XPU] Remove CUDA-only dependencies from Unlimited-OCR-2 DASH attention

- 链接: https://github.com/vllm-project/vllm/pull/66495
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_unlimited_ocr.py`；关联提交 `d838863e2ba9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+24/-12，可读 patch 109 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +16/-3 (19 lines); hunks: -7,13 +7,24; -56,7 +67,7 @@ def _prefill_graph_segments(worker):; symbols: _attention_class_names, _prefill_graph_segments, test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure，涉及 `_attention_class_names, _prefill_graph_segments, test_unlimited_ocr2_batched_pages`；`.buildkite/intel_jobs/models_multimodal_intel.yaml` modified +0/-1 (1 lines); hunks: -100,7 +100,6 @@ steps:；`vllm/v1/attention/ops/dash_attention.py` modified +8/-8 (16 lines); hunks: -12,7 +12,7; -50,8 +50,8 @@ def _rope(; symbols: _rope, flash_dash_attention，涉及 `_rope, flash_dash_attention`。
- 代码 diff 细节:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +16/-3 (19 lines); hunks: -7,13 +7,24; -56,7 +67,7 @@ def _prefill_graph_segments(worker):; symbols: _attention_class_names, _prefill_graph_segments, test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure
  - `.buildkite/intel_jobs/models_multimodal_intel.yaml` modified +0/-1 (1 lines); hunks: -100,7 +100,6 @@ steps:
  - `vllm/v1/attention/ops/dash_attention.py` modified +8/-8 (16 lines); hunks: -12,7 +12,7; -50,8 +50,8 @@ def _rope(; symbols: _rope, flash_dash_attention
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +16/-3
  - runtime: `.buildkite/intel_jobs/models_multimodal_intel.yaml` modified +0/-1; `vllm/v1/attention/ops/dash_attention.py` modified +8/-8
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/generation/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66859 - [MoE] Replace routed-scale bool flags with a RoutedScaleMode enum

- 链接: https://github.com/vllm-project/vllm/pull/66859
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `c9c36486c3f7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+139/-73，可读 patch 657 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr.py` modified +4/-1 (5 lines); hunks: -64,6 +64,7; -325,7 +326,9 @@ def __init__(self, vllm_config: VllmConfig, prefix: str):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +4/-1 (5 lines); hunks: -64,6 +64,7; -325,7 +326,9 @@ def __init__(self, vllm_config: VllmConfig, prefix: str):; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #66638 - [Bugfix][Multimodal] Cache multi-page Unlimited-OCR-2 requests in the processor cache

- 链接: https://github.com/vllm-project/vllm/pull/66638
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `2a14a5e47782`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+66/-3，可读 patch 100 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +61/-0 (61 lines); hunks: -13,6 +13,8; -158,6 +160,65 @@ def test_image_cache_identity_without_cropping(kwargs_on_in...; symbols: test_v2_output_window_reaches_runtime_config, test_image_cache_identity_without_cropping, test_v2_multi_page_request_uses_processor_cache, test_v2_partial_cache_hit_matches_uncached_request，涉及 `test_v2_output_window_reaches_runtime_config, test_image_cache_identity_without_cropping, test_v2_multi_page_request_uses_processor_cache`；`vllm/model_executor/models/unlimited_ocr.py` modified +5/-3 (8 lines); hunks: -197,7 +197,7 @@ def get_image_size_with_most_features(self) -> ImageSize:; -282,11 +282,13 @@ def _cached_apply_hf_processor(; symbols: get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor, _cached_apply_hf_processor，涉及 `get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor, _cached_apply_hf_processor`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +61/-0 (61 lines); hunks: -13,6 +13,8; -158,6 +160,65 @@ def test_image_cache_identity_without_cropping(kwargs_on_in...; symbols: test_v2_output_window_reaches_runtime_config, test_image_cache_identity_without_cropping, test_v2_multi_page_request_uses_processor_cache, test_v2_partial_cache_hit_matches_uncached_request
  - `vllm/model_executor/models/unlimited_ocr.py` modified +5/-3 (8 lines); hunks: -197,7 +197,7 @@ def get_image_size_with_most_features(self) -> ImageSize:; -282,11 +282,13 @@ def _cached_apply_hf_processor(; symbols: get_image_size_with_most_features, UnlimitedOCRMultiModalProcessor, _cached_apply_hf_processor
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +61/-0
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +5/-3
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66982 - [XPU][Test] Skip Unlimited-OCR-2 tests on non-CUDA platforms

- 链接: https://github.com/vllm-project/vllm/pull/66982
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`；关联提交 `cf5cb6ca3383`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+4/-2，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-1 (3 lines); hunks: -11,7 +11,8；`tests/v1/attention/test_unlimited_ocr2.py` modified +2/-1 (3 lines); hunks: -14,7 +14,8。
- 代码 diff 细节:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-1 (3 lines); hunks: -11,7 +11,8
  - `tests/v1/attention/test_unlimited_ocr2.py` modified +2/-1 (3 lines); hunks: -14,7 +14,8
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +2/-1; `tests/v1/attention/test_unlimited_ocr2.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #61452 - [Core][KV Cache] Move KV cache allocation policy out of KVCacheSpecs (RFC #42449 part 2)

- 链接: https://github.com/vllm-project/vllm/pull/61452
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/v1/attention/test_unlimited_ocr2.py`；关联提交 `43c1db8c9f30`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 290 个文件，+6665/-8195，可读 patch 32121 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/v1/attention/test_unlimited_ocr2.py` modified +9/-8 (17 lines); hunks: -300,24 +300,25 @@ def decode(cached_summaries=True):; symbols: decode, test_rswa_keeps_input_and_bounds_1000_output_tokens，涉及 `decode, test_rswa_keeps_input_and_bounds_1000_output_tokens`；`vllm/model_executor/layers/mamba/abstract.py` modified +43/-10 (53 lines); hunks: -13,7 +13,8; -76,11 +77,18 @@ def get_prefill_checkpoint_alignment(self) -> int | None:; symbols: MambaBase, get_prefill_checkpoint_alignment, get_kv_cache_spec, get_kv_cache_checkpoint_alignment，涉及 `MambaBase, get_prefill_checkpoint_alignment, get_kv_cache_spec`；`vllm/model_executor/models/whisper_causal.py` modified +15/-21 (36 lines); hunks: -38,7 +38,8; -125,7 +126,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, create_whisper_attention_backend_with_block_pooling, __init__，涉及 `forward, create_whisper_attention_backend_with_block_pooling, __init__`；`vllm/models/deepseek_v41/nvidia/model_state.py` modified +23/-11 (34 lines); hunks: -387,26 +387,26 @@ def prepare_attn(; -718,7 +718,7 @@ def prepare(desc: BatchExecutionDescriptor) -> None:; symbols: prepare_attn, prepare, _agree_across_dp, _init_replay_attn_groups，涉及 `prepare_attn, prepare, _agree_across_dp`。
- 代码 diff 细节:
  - `tests/v1/attention/test_unlimited_ocr2.py` modified +9/-8 (17 lines); hunks: -300,24 +300,25 @@ def decode(cached_summaries=True):; symbols: decode, test_rswa_keeps_input_and_bounds_1000_output_tokens
  - `vllm/model_executor/layers/mamba/abstract.py` modified +43/-10 (53 lines); hunks: -13,7 +13,8; -76,11 +77,18 @@ def get_prefill_checkpoint_alignment(self) -> int | None:; symbols: MambaBase, get_prefill_checkpoint_alignment, get_kv_cache_spec, get_kv_cache_checkpoint_alignment
  - `vllm/model_executor/models/whisper_causal.py` modified +15/-21 (36 lines); hunks: -38,7 +38,8; -125,7 +126,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, create_whisper_attention_backend_with_block_pooling, __init__
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +23/-11 (34 lines); hunks: -387,26 +387,26 @@ def prepare_attn(; -718,7 +718,7 @@ def prepare(desc: BatchExecutionDescriptor) -> None:; symbols: prepare_attn, prepare, _agree_across_dp, _init_replay_attn_groups
  - `vllm/models/kimi_k3/nvidia/gqa_draft.py` modified +19/-15 (34 lines); hunks: -10,7 +10,8; -20,7 +21,7; symbols: _fit_draft_page, GQADraftKVCacheGrouping, get_kv_cache_groups
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/v1/attention/test_unlimited_ocr2.py` modified +9/-8
  - runtime: `vllm/model_executor/layers/mamba/abstract.py` modified +43/-10; `vllm/model_executor/models/whisper_causal.py` modified +15/-21; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +23/-11; `vllm/models/kimi_k3/nvidia/gqa_draft.py` modified +19/-15; `vllm/models/inkling/amd/attention.py` modified +12/-15; `vllm/models/inkling/nvidia/attention.py` modified +12/-15
- 验证与风险: 选中的变更文件包含测试 `tests/v1/attention/test_unlimited_ocr2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66473 - [Bugfix][Multimodal] Domain-separate content digests and caller uuids in mm hashes

- 链接: https://github.com/vllm-project/vllm/pull/66473
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_unlimited_ocr.py`；关联提交 `dfbda4bfc667`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+61/-8，可读 patch 128 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ def test_image_cache_identity_across_image_counts(; symbols: test_image_cache_identity_across_image_counts，涉及 `test_image_cache_identity_across_image_counts`；`vllm/multimodal/processing/inputs.py` modified +12/-2 (14 lines); hunks: -16,6 +16,15; -93,7 +102,8 @@ def get_mm_hashes(; symbols: ProcessorInputs, get_mm_hashes，涉及 `ProcessorInputs, get_mm_hashes`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ def test_image_cache_identity_across_image_counts(; symbols: test_image_cache_identity_across_image_counts
  - `vllm/multimodal/processing/inputs.py` modified +12/-2 (14 lines); hunks: -16,6 +16,15; -93,7 +102,8 @@ def get_mm_hashes(; symbols: ProcessorInputs, get_mm_hashes
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +1/-1
  - runtime: `vllm/multimodal/processing/inputs.py` modified +12/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66031 - [ROCm] Add AITER CK DASH attention for Unlimited-OCR-2

- 链接: https://github.com/vllm-project/vllm/pull/66031
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`；关联提交 `7c85560a26d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+200/-44，可读 patch 432 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +18/-15 (33 lines); hunks: -9,21 +9,24; -107,8 +110,8 @@ def test_unlimited_ocr2_batched_pages(; symbols: _attention_class_names, test_unlimited_ocr2_batched_pages，涉及 `_attention_class_names, test_unlimited_ocr2_batched_pages`；`tests/models/multimodal/processing/test_unlimited_ocr.py` modified +19/-0 (19 lines); hunks: -11,6 +11,7; -345,3 +346,21 @@ def test_v2_preprocessed_features_validate_page_layout_at_a...; symbols: test_v2_preprocessed_features_validate_page_layout_at_admission, test_v2_rocm_defaults_select_aiter_for_dash_and_vision，涉及 `test_v2_preprocessed_features_validate_page_layout_at_admission, test_v2_rocm_defaults_select_aiter_for_dash_and_vision`；`tests/v1/attention/test_unlimited_ocr2.py` modified +94/-21 (115 lines); hunks: -12,10 +12,18; -107,14 +115,10 @@ def test_page_filter_excludes_other_page_remote_values():; symbols: test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets, test_rswa_keeps_input_and_bounds_1000_output_tokens，涉及 `test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets`；`vllm/model_executor/models/config.py` modified +17/-4 (21 lines); hunks: -476,6 +476,7 @@ def verify_and_update_model_config(model_config: "ModelConfi...; -522,24 +523,36 @@ def _configure_v2(vllm_config: "VllmConfig") -> None:; symbols: verify_and_update_model_config, _configure_v2，涉及 `verify_and_update_model_config, _configure_v2`。
- 代码 diff 细节:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +18/-15 (33 lines); hunks: -9,21 +9,24; -107,8 +110,8 @@ def test_unlimited_ocr2_batched_pages(; symbols: _attention_class_names, test_unlimited_ocr2_batched_pages
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +19/-0 (19 lines); hunks: -11,6 +11,7; -345,3 +346,21 @@ def test_v2_preprocessed_features_validate_page_layout_at_a...; symbols: test_v2_preprocessed_features_validate_page_layout_at_admission, test_v2_rocm_defaults_select_aiter_for_dash_and_vision
  - `tests/v1/attention/test_unlimited_ocr2.py` modified +94/-21 (115 lines); hunks: -12,10 +12,18; -107,14 +115,10 @@ def test_page_filter_excludes_other_page_remote_values():; symbols: test_page_filter_excludes_other_page_remote_values, test_paged_decode_graph_replay_tracks_requests_and_page_markers, test_paged_decode_large_physical_cache_offsets, test_rswa_keeps_input_and_bounds_1000_output_tokens
  - `vllm/model_executor/models/config.py` modified +17/-4 (21 lines); hunks: -476,6 +476,7 @@ def verify_and_update_model_config(model_config: "ModelConfi...; -522,24 +523,36 @@ def _configure_v2(vllm_config: "VllmConfig") -> None:; symbols: verify_and_update_model_config, _configure_v2
  - `.buildkite/test_areas/models_multimodal.yaml` modified +15/-0 (15 lines); hunks: -78,8 +78,23 @@ steps:
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +18/-15; `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +19/-0; `tests/v1/attention/test_unlimited_ocr2.py` modified +94/-21
  - runtime: `vllm/model_executor/models/config.py` modified +17/-4; `.buildkite/test_areas/models_multimodal.yaml` modified +15/-0; `vllm/v1/attention/ops/dash_attention.py` modified +30/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`, `tests/v1/attention/test_unlimited_ocr2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68254 - [Bugfix][Multimodal] Turn off the extensible KV cache for Unlimited-OCR-2

- 链接: https://github.com/vllm-project/vllm/pull/68254
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`；关联提交 `5173b1d5607a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+47/-0，可读 patch 68 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +30/-0 (30 lines); hunks: -221,6 +221,36 @@ def test_unlimited_ocr2_batched_pages(; symbols: test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_starts_with_default_kv_cache, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure，涉及 `test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_starts_with_default_kv_cache, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure`；`tests/models/multimodal/processing/test_unlimited_ocr.py` modified +11/-0 (11 lines); hunks: -25,6 +25,17 @@ def test_v2_output_window_reaches_runtime_config(overrides, e...; symbols: test_v2_output_window_reaches_runtime_config, test_v2_turns_off_requested_extensible_kv_cache, test_v2_dummy_layers_preserve_dash_configuration，涉及 `test_v2_output_window_reaches_runtime_config, test_v2_turns_off_requested_extensible_kv_cache, test_v2_dummy_layers_preserve_dash_configuration`；`vllm/model_executor/models/config.py` modified +6/-0 (6 lines); hunks: -481,6 +481,12 @@ def _configure_v2(vllm_config: "VllmConfig") -> None:; symbols: _configure_v2，涉及 `_configure_v2`。
- 代码 diff 细节:
  - `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +30/-0 (30 lines); hunks: -221,6 +221,36 @@ def test_unlimited_ocr2_batched_pages(; symbols: test_unlimited_ocr2_batched_pages, test_unlimited_ocr2_starts_with_default_kv_cache, test_unlimited_ocr2_chunked_prefill_under_encoder_pressure
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +11/-0 (11 lines); hunks: -25,6 +25,17 @@ def test_v2_output_window_reaches_runtime_config(overrides, e...; symbols: test_v2_output_window_reaches_runtime_config, test_v2_turns_off_requested_extensible_kv_cache, test_v2_dummy_layers_preserve_dash_configuration
  - `vllm/model_executor/models/config.py` modified +6/-0 (6 lines); hunks: -481,6 +481,12 @@ def _configure_v2(vllm_config: "VllmConfig") -> None:; symbols: _configure_v2
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/generation/test_unlimited_ocr.py` modified +30/-0; `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +11/-0
  - runtime: `vllm/model_executor/models/config.py` modified +6/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/generation/test_unlimited_ocr.py`, `tests/models/multimodal/processing/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68623 - [Bugfix][Multimodal] Match multimodal token counts to the processor for Unlimited-OCR, DeepSeek-OCR, MiniCPM-V 4.6 and MiniCPM-OCR

- 链接: https://github.com/vllm-project/vllm/pull/68623
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_unlimited_ocr.py`, `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `3fadb96f1cae`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+1497/-116，可读 patch 2093 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +24/-0 (24 lines); hunks: -172,6 +172,30 @@ def test_image_cache_identity_without_cropping(kwargs_on_in...; symbols: test_image_cache_identity_without_cropping, test_request_crop_kwargs_match_processed_image_tokens, test_v2_multi_page_request_uses_processor_cache，涉及 `test_image_cache_identity_without_cropping, test_request_crop_kwargs_match_processed_image_tokens, test_v2_multi_page_request_uses_processor_cache`；`vllm/model_executor/models/unlimited_ocr.py` modified +3/-20 (23 lines); hunks: -215,9 +215,6 @@ def _get_prompt_updates(; -229,23 +226,9 @@ def get_replacement_unlimited_ocr(item_idx: int):; symbols: _get_prompt_updates, get_replacement_unlimited_ocr，涉及 `_get_prompt_updates, get_replacement_unlimited_ocr`。
- 代码 diff 细节:
  - `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +24/-0 (24 lines); hunks: -172,6 +172,30 @@ def test_image_cache_identity_without_cropping(kwargs_on_in...; symbols: test_image_cache_identity_without_cropping, test_request_crop_kwargs_match_processed_image_tokens, test_v2_multi_page_request_uses_processor_cache
  - `vllm/model_executor/models/unlimited_ocr.py` modified +3/-20 (23 lines); hunks: -215,9 +215,6 @@ def _get_prompt_updates(; -229,23 +226,9 @@ def get_replacement_unlimited_ocr(item_idx: int):; symbols: _get_prompt_updates, get_replacement_unlimited_ocr
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/processing/test_unlimited_ocr.py` modified +24/-0
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +3/-20
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_unlimited_ocr.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71947 - [PP] Unify intermediate tensor specs across the model runner and transports

- 链接: https://github.com/vllm-project/vllm/pull/71947
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `ca91696c6bf8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+550/-447，可读 patch 1789 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr.py` modified +6/-1 (7 lines); hunks: -358,8 +358,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +6/-1 (7 lines); hunks: -358,8 +358,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +6/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #72092 - [Refactor][Models] Remove dead code from modeling files

- 链接: https://github.com/vllm-project/vllm/pull/72092
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/unlimited_ocr.py`；关联提交 `b0372ea0b95e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 130 个文件，+54/-799，可读 patch 2348 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -103,6 +103,7; -393,9 +394,8 @@ class UnlimitedOCR2TextForCausalLM(DeepseekV2ForCausalLM):; symbols: UnlimitedOCR2TextForCausalLM, UnlimitedOCRForCausalLM, get_mrope_input_positions，涉及 `UnlimitedOCR2TextForCausalLM, UnlimitedOCRForCausalLM, get_mrope_input_positions`。
- 代码 diff 细节:
  - `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2 (4 lines); hunks: -103,6 +103,7; -393,9 +394,8 @@ class UnlimitedOCR2TextForCausalLM(DeepseekV2ForCausalLM):; symbols: UnlimitedOCR2TextForCausalLM, UnlimitedOCRForCausalLM, get_mrope_input_positions
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/unlimited_ocr.py
@@ -103,6 +103,7 @@
+from .interfaces import SupportsMRoPE
@@ -393,9 +394,8 @@ class UnlimitedOCR2TextForCausalLM(DeepseekV2ForCausalLM):
-class UnlimitedOCRForCausalLM(DeepseekOCRForCausalLM):
+class UnlimitedOCRForCausalLM(DeepseekOCRForCausalLM, SupportsMRoPE):
-    supports_mrope = True
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/unlimited_ocr.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/unlimited_ocr.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #71612 - [MM] Support mm_device_do_normalize for DeepSeek-OCR

- 状态/时间: merged / 2026-12-07T09:12:42Z

百度两个 checkpoint 均使用 DeepSeek-OCR 的视觉编码路径。Unlimited-OCR 一代覆写了分词逻辑，多图请求会禁用裁块，此次改动将归一化开关继续传给共享处理器。Unlimited-OCR-2 继承分词逻辑，保留自己的按宽高比填充整页实现。核对多页输入或计时时要保留这一区别。[两种处理器](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/transformers_utils/processors/unlimited_ocr.py#L30-L64) · [模型继承关系](https://github.com/vllm-project/vllm/blob/c1cfda79fab0edf9994f48a5124dc504430925d8/vllm/model_executor/models/unlimited_ocr.py#L399-L406)。

```python
cropping=cropping,
do_normalize=do_normalize,
```

共享模型在编码前归一化整页和非空裁块。上游测试对 `baidu/Unlimited-OCR` 和 `baidu/Unlimited-OCR-2` 分别比较原始 uint8 经 native 变换后的数值与主机参考。作者报告两个 checkpoint 在 H200 上的贪心输出 token 一致，另行测试 encoder graph 的模型是 DeepSeek-OCR。[完整 diff，共 5 个文件、295 行，+87/−10](https://github.com/vllm-project/vllm/pull/71612/files) · [共享实现及测试](../deepseek-ocr/README.zh.md#pr-71612---mm-support-mm_device_do_normalize-for-deepseek-ocr) · [上游实测](https://github.com/vllm-project/vllm/pull/71612)。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
