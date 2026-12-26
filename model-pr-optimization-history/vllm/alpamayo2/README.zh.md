# vLLM Alpamayo 2 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `tests/models/multimodal/processing/test_alpamayo2_edge.py` | [#67585](https://github.com/vllm-project/vllm/pull/67585) |
| `tests/models/multimodal/processing/test_alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957) |
| `vllm/model_executor/models/alpamayo2_edge.py` | [#67585](https://github.com/vllm-project/vllm/pull/67585), [#73561](https://github.com/vllm-project/vllm/pull/73561) |
| `vllm/model_executor/models/alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/tokenizers/alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/transformers_utils/configs/alpamayo2_edge.py` | [#67585](https://github.com/vllm-project/vllm/pull/67585) |
| `vllm/transformers_utils/configs/alpamayo2_super.py` | [#62957](https://github.com/vllm-project/vllm/pull/62957), [#65158](https://github.com/vllm-project/vllm/pull/65158) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 4
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 5
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-22 | [#62957](https://github.com/vllm-project/vllm/pull/62957) | merged | [Model] Add Alpamayo 2 Super (reasoning model) | `vllm/tokenizers/alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `tests/models/multimodal/processing/test_alpamayo2_super.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/tokenizers/alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-12-03 | [#67585](https://github.com/vllm-project/vllm/pull/67585) | merged | [Model] Add Alpamayo 2 Edge (reasoning model) | `vllm/model_executor/models/alpamayo2_edge.py`, `tests/models/multimodal/processing/test_alpamayo2_edge.py`, `vllm/transformers_utils/configs/alpamayo2_edge.py` |
| 2026-12-11 | [#73561](https://github.com/vllm-project/vllm/pull/73561) | merged | [MM] Support mm_device_do_normalize for Cosmos3-Edge | `vllm/model_executor/models/alpamayo2_edge.py` |

## 逐 PR diff 审计卡

### PR #62957 - [Model] Add Alpamayo 2 Super (reasoning model)

- 链接: https://github.com/vllm-project/vllm/pull/62957
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `vllm/tokenizers/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py`；关联提交 `f42421354d47`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+374/-0，可读 patch 462 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/tokenizers/alpamayo2_super.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: Alpamayo2SuperTokenizer, from_pretrained，涉及 `Alpamayo2SuperTokenizer, from_pretrained`；`vllm/model_executor/models/alpamayo2_super.py` added +98/-0 (98 lines); hunks: -0,0 +1,98; symbols: Alpamayo2SuperProcessingInfo, get_hf_config, get_supported_mm_limits, get_mm_max_tokens_per_item，涉及 `Alpamayo2SuperProcessingInfo, get_hf_config, get_supported_mm_limits`；`tests/models/multimodal/processing/test_alpamayo2_super.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: processor, test_tokenizer_adds_trajectory_and_special_tokens, test_images_use_the_config_pixel_budget, test_video_input_is_rejected，涉及 `processor, test_tokenizer_adds_trajectory_and_special_tokens, test_images_use_the_config_pixel_budget`；`vllm/transformers_utils/configs/alpamayo2_super.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: Alpamayo2SuperConfig, __init__，涉及 `Alpamayo2SuperConfig, __init__`。
- 代码 diff 细节:
  - `vllm/tokenizers/alpamayo2_super.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: Alpamayo2SuperTokenizer, from_pretrained
  - `vllm/model_executor/models/alpamayo2_super.py` added +98/-0 (98 lines); hunks: -0,0 +1,98; symbols: Alpamayo2SuperProcessingInfo, get_hf_config, get_supported_mm_limits, get_mm_max_tokens_per_item
  - `tests/models/multimodal/processing/test_alpamayo2_super.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: processor, test_tokenizer_adds_trajectory_and_special_tokens, test_images_use_the_config_pixel_budget, test_video_input_is_rejected
  - `vllm/transformers_utils/configs/alpamayo2_super.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: Alpamayo2SuperConfig, __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/tokenizers/alpamayo2_super.py` added +109/-0; `vllm/model_executor/models/alpamayo2_super.py` added +98/-0; `vllm/transformers_utils/configs/alpamayo2_super.py` added +62/-0
  - tests: `tests/models/multimodal/processing/test_alpamayo2_super.py` added +81/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_alpamayo2_super.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- 链接: https://github.com/vllm-project/vllm/pull/65158
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/alpamayo2_super.py`, `vllm/tokenizers/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py`；关联提交 `9b9bd049a736`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1847 个文件，+15690/-15306，可读 patch 84674 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/tokenizers/alpamayo2_super.py` modified +3/-3 (6 lines); hunks: -3,11 +3,11；`vllm/model_executor/models/alpamayo2_super.py` modified +2/-2 (4 lines); hunks: -2,8 +2,8；`vllm/transformers_utils/configs/alpamayo2_super.py` modified +2/-2 (4 lines); hunks: -2,8 +2,8。
- 代码 diff 细节:
  - `vllm/tokenizers/alpamayo2_super.py` modified +3/-3 (6 lines); hunks: -3,11 +3,11
  - `vllm/model_executor/models/alpamayo2_super.py` modified +2/-2 (4 lines); hunks: -2,8 +2,8
  - `vllm/transformers_utils/configs/alpamayo2_super.py` modified +2/-2 (4 lines); hunks: -2,8 +2,8
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/tokenizers/alpamayo2_super.py` modified +3/-3; `vllm/model_executor/models/alpamayo2_super.py` modified +2/-2; `vllm/transformers_utils/configs/alpamayo2_super.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/tokenizers/alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_alpamayo2_super.py`, `vllm/model_executor/models/alpamayo2_super.py`, `vllm/tokenizers/alpamayo2_super.py`, `vllm/transformers_utils/configs/alpamayo2_super.py`；关联提交 `1bd28e713bb9`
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

### PR #67585 - [Model] Add Alpamayo 2 Edge (reasoning model)

- 链接: https://github.com/vllm-project/vllm/pull/67585
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/processing/test_alpamayo2_edge.py`, `vllm/model_executor/models/alpamayo2_edge.py`, `vllm/transformers_utils/configs/alpamayo2_edge.py`；关联提交 `1a3ea0d94d46`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+261/-0，可读 patch 313 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/alpamayo2_edge.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: Alpamayo2EdgeProcessingInfo, get_hf_config, get_supported_mm_limits, get_mm_max_tokens_per_item，涉及 `Alpamayo2EdgeProcessingInfo, get_hf_config, get_supported_mm_limits`；`tests/models/multimodal/processing/test_alpamayo2_edge.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: processor, _grid_and_tokens, test_images_use_the_checkpoint_pixel_budget, test_pre_resized_frames_keep_their_size，涉及 `processor, _grid_and_tokens, test_images_use_the_checkpoint_pixel_budget`；`vllm/transformers_utils/configs/alpamayo2_edge.py` added +53/-0 (53 lines); hunks: -0,0 +1,53; symbols: Alpamayo2EdgeConfig, __init__，涉及 `Alpamayo2EdgeConfig, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/alpamayo2_edge.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: Alpamayo2EdgeProcessingInfo, get_hf_config, get_supported_mm_limits, get_mm_max_tokens_per_item
  - `tests/models/multimodal/processing/test_alpamayo2_edge.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: processor, _grid_and_tokens, test_images_use_the_checkpoint_pixel_budget, test_pre_resized_frames_keep_their_size
  - `vllm/transformers_utils/configs/alpamayo2_edge.py` added +53/-0 (53 lines); hunks: -0,0 +1,53; symbols: Alpamayo2EdgeConfig, __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/alpamayo2_edge.py` added +102/-0; `vllm/transformers_utils/configs/alpamayo2_edge.py` added +53/-0
  - tests: `tests/models/multimodal/processing/test_alpamayo2_edge.py` added +85/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/processing/test_alpamayo2_edge.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #73561 - [MM] Support mm_device_do_normalize for Cosmos3-Edge

- 链接: https://github.com/vllm-project/vllm/pull/73561
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/alpamayo2_edge.py`；关联提交 `e0a4fb81bee6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+59/-3，可读 patch 136 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/alpamayo2_edge.py` modified +3/-0 (3 lines); hunks: -54,6 +54,9 @@ def get_supported_mm_processor_kwargs(self) -> dict[str, set[s...; symbols: get_supported_mm_processor_kwargs, Alpamayo2EdgeForConditionalGeneration，涉及 `get_supported_mm_processor_kwargs, Alpamayo2EdgeForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/alpamayo2_edge.py` modified +3/-0 (3 lines); hunks: -54,6 +54,9 @@ def get_supported_mm_processor_kwargs(self) -> dict[str, set[s...; symbols: get_supported_mm_processor_kwargs, Alpamayo2EdgeForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/alpamayo2_edge.py
@@ -54,6 +54,9 @@ def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
+    # Not validated for Alpamayo2-Edge; keep CPU-side normalization.
+    supports_mm_device_do_normalize = False
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/alpamayo2_edge.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/alpamayo2_edge.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
