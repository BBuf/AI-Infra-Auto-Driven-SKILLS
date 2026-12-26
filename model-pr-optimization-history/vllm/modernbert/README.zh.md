# vLLM ModernBERT 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` | [#53101](https://github.com/vllm-project/vllm/pull/53101), [#53589](https://github.com/vllm-project/vllm/pull/53589), [#57364](https://github.com/vllm-project/vllm/pull/57364), [#63281](https://github.com/vllm-project/vllm/pull/63281), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#68505](https://github.com/vllm-project/vllm/pull/68505) |
| `vllm/model_executor/models/modernbert.py` | [#16188](https://github.com/vllm-project/vllm/pull/16188), [#16229](https://github.com/vllm-project/vllm/pull/16229), [#16648](https://github.com/vllm-project/vllm/pull/16648), [#17986](https://github.com/vllm-project/vllm/pull/17986), [#18132](https://github.com/vllm-project/vllm/pull/18132), [#18838](https://github.com/vllm-project/vllm/pull/18838), [#19100](https://github.com/vllm-project/vllm/pull/19100), [#20067](https://github.com/vllm-project/vllm/pull/20067), [#20927](https://github.com/vllm-project/vllm/pull/20927), [#20930](https://github.com/vllm-project/vllm/pull/20930), [#21058](https://github.com/vllm-project/vllm/pull/21058), [#21128](https://github.com/vllm-project/vllm/pull/21128), ... (49 total) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 54
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 55
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2025-04-16 | [#16648](https://github.com/vllm-project/vllm/pull/16648) | merged | [Model] support modernbert | `vllm/model_executor/models/modernbert.py` |
| 2025-05-14 | [#17986](https://github.com/vllm-project/vllm/pull/17986) | merged | [New Model]: support GTE NewModel | `vllm/model_executor/models/modernbert.py` |
| 2025-05-15 | [#18132](https://github.com/vllm-project/vllm/pull/18132) | merged | Update deprecated type hinting in `models` | `vllm/model_executor/models/modernbert.py` |
| 2025-05-29 | [#18838](https://github.com/vllm-project/vllm/pull/18838) | merged | Prevent the cross-encoder logic from being applied to classification tasks | `vllm/model_executor/models/modernbert.py` |
| 2025-06-03 | [#19100](https://github.com/vllm-project/vllm/pull/19100) | merged | [Misc] Add SPDX-FileCopyrightText | `vllm/model_executor/models/modernbert.py` |
| 2025-06-19 | [#16188](https://github.com/vllm-project/vllm/pull/16188) | merged | Support embedding models in V1 | `vllm/model_executor/models/modernbert.py` |
| 2025-06-25 | [#20067](https://github.com/vllm-project/vllm/pull/20067) | merged | [Fix] Support cls pooling in ModernBertPooler | `vllm/model_executor/models/modernbert.py` |
| 2025-07-16 | [#20927](https://github.com/vllm-project/vllm/pull/20927) | merged | [Model] Consolidate pooler implementations | `vllm/model_executor/models/modernbert.py` |
| 2025-07-17 | [#21058](https://github.com/vllm-project/vllm/pull/21058) | merged | [Model] Update pooling model interface | `vllm/model_executor/models/modernbert.py` |
| 2025-07-18 | [#21128](https://github.com/vllm-project/vllm/pull/21128) | merged | [Core] Set pooling params based on task and model | `vllm/model_executor/models/modernbert.py` |
| 2025-07-21 | [#21227](https://github.com/vllm-project/vllm/pull/21227) | merged | [Model][1/N] Support multiple poolers at model level | `vllm/model_executor/models/modernbert.py` |
| 2025-07-25 | [#21585](https://github.com/vllm-project/vllm/pull/21585) | merged | [V1] Get supported tasks from model runner instead of model config | `vllm/model_executor/models/modernbert.py` |
| 2025-07-31 | [#21747](https://github.com/vllm-project/vllm/pull/21747) | merged | [Model][CI] Let more pooling models support v1 | `vllm/model_executor/models/modernbert.py` |
| 2025-08-09 | [#21901](https://github.com/vllm-project/vllm/pull/21901) | merged | [Bugfix] Fix ModernBert cuda graph capturing in v1 | `vllm/model_executor/models/modernbert.py` |
| 2025-08-11 | [#20930](https://github.com/vllm-project/vllm/pull/20930) | merged | [Model] Pooling models default to using chunked prefill & prefix caching if supported. | `vllm/model_executor/models/modernbert.py` |
| 2025-08-12 | [#22637](https://github.com/vllm-project/vllm/pull/22637) | merged | [Bugfix] Fix ModernBert load & Enable sliding window attention for bidirectional attention. | `vllm/model_executor/models/modernbert.py` |
| 2025-08-22 | [#23154](https://github.com/vllm-project/vllm/pull/23154) | merged | [Attention] Refactor AttentionMetadata Preparation for Encoder-only Models | `vllm/model_executor/models/modernbert.py` |
| 2025-08-27 | [#23736](https://github.com/vllm-project/vllm/pull/23736) | merged | [Model] Explicit `default_pooling_type` interface | `vllm/model_executor/models/modernbert.py` |
| 2025-08-29 | [#23434](https://github.com/vllm-project/vllm/pull/23434) | merged | [V0 Deprecation] Remove pooling model support in V0 | `vllm/model_executor/models/modernbert.py` |
| 2025-09-09 | [#23810](https://github.com/vllm-project/vllm/pull/23810) | merged | [Model] Systematic support for fp32 head, pooling models part | `vllm/model_executor/models/modernbert.py` |
| 2025-09-27 | [#16229](https://github.com/vllm-project/vllm/pull/16229) | merged | [Bugfix] Merge MM embeddings by index instead of token IDs | `vllm/model_executor/models/modernbert.py` |
| 2025-10-05 | [#26247](https://github.com/vllm-project/vllm/pull/26247) | merged | Convert formatting to use `ruff` instead of `yapf` + `isort` | `vllm/model_executor/models/modernbert.py` |
| 2025-10-07 | [#26340](https://github.com/vllm-project/vllm/pull/26340) | merged | [Model] Add support for ModernBertForTokenClassification | `vllm/model_executor/models/modernbert.py` |
| 2025-10-12 | [#26633](https://github.com/vllm-project/vllm/pull/26633) | merged | Update `Optional[x]` -> `x \| None` and `Union[x, y]` to `x \| y` | `vllm/model_executor/models/modernbert.py` |
| 2025-10-15 | [#25370](https://github.com/vllm-project/vllm/pull/25370) | merged | [Model][2/N] Improve all pooling task \| Support multi-vector retrieval | `vllm/model_executor/models/modernbert.py` |
| 2025-10-16 | [#27008](https://github.com/vllm-project/vllm/pull/27008) | merged | [Bugfix] Correct LayerNorm epsilon parameter in modernbert.py | `vllm/model_executor/models/modernbert.py` |
| 2025-11-13 | [#27583](https://github.com/vllm-project/vllm/pull/27583) | merged | Rename clashing method names for vLLM model protocol | `vllm/model_executor/models/modernbert.py` |
| 2025-11-28 | [#26623](https://github.com/vllm-project/vllm/pull/26623) | merged | Improve enable chunked_prefill & prefix_caching logic. | `vllm/model_executor/models/modernbert.py` |
| 2025-12-02 | [#29802](https://github.com/vllm-project/vllm/pull/29802) | merged | Fix some Transformers nightly tests | `vllm/model_executor/models/modernbert.py` |
| 2025-12-11 | [#30389](https://github.com/vllm-project/vllm/pull/30389) | merged | Standardise `get_rope` to use `rope_parameters["partial_rotary_factor"]`, not `rotary_dim` | `vllm/model_executor/models/modernbert.py` |
| 2026-01-05 | [#31669](https://github.com/vllm-project/vllm/pull/31669) | merged | [Misc][Model][Refactor] Pass the prefix into Linear layers | `vllm/model_executor/models/modernbert.py` |
| 2026-01-07 | [#31897](https://github.com/vllm-project/vllm/pull/31897) | merged | [Refactor] Clean up pooler modules | `vllm/model_executor/models/modernbert.py` |
| 2026-01-08 | [#31951](https://github.com/vllm-project/vllm/pull/31951) | merged | [Chore] Further cleanup pooler | `vllm/model_executor/models/modernbert.py` |
| 2026-01-09 | [#31973](https://github.com/vllm-project/vllm/pull/31973) | merged | [Model] Reorganize pooling layers | `vllm/model_executor/models/modernbert.py` |
| 2026-01-09 | [#31916](https://github.com/vllm-project/vllm/pull/31916) | merged | [1/N][Attention] Restructure attention: move files | `vllm/model_executor/models/modernbert.py` |
| 2026-01-10 | [#32026](https://github.com/vllm-project/vllm/pull/32026) | merged | [Refactor] Separate sequence and token pooling types | `vllm/model_executor/models/modernbert.py` |
| 2026-01-12 | [#32119](https://github.com/vllm-project/vllm/pull/32119) | merged | [Model] Avoid hardcoding pooling type | `vllm/model_executor/models/modernbert.py` |
| 2026-01-12 | [#32148](https://github.com/vllm-project/vllm/pull/32148) | merged | [Model] Standardize pooling heads | `vllm/model_executor/models/modernbert.py` |
| 2026-01-13 | [#32243](https://github.com/vllm-project/vllm/pull/32243) | merged | [Bugfix] Replace `PoolingParams.normalize` with `use_activation` | `vllm/model_executor/models/modernbert.py` |
| 2026-01-26 | [#33063](https://github.com/vllm-project/vllm/pull/33063) | merged | [Chore] Update type annotation of `input_ids` in model forward | `vllm/model_executor/models/modernbert.py` |
| 2026-01-27 | [#32064](https://github.com/vllm-project/vllm/pull/32064) | merged | [5/N][Attention] Finish eliminating `vllm/attention` folder | `vllm/model_executor/models/modernbert.py` |
| 2026-06-09 | [#44040](https://github.com/vllm-project/vllm/pull/44040) | merged | [ROCm][CI] Stabilize ModernBERT token-classification parity against Hugging Face | `vllm/model_executor/models/modernbert.py` |
| 2026-07-09 | [#43896](https://github.com/vllm-project/vllm/pull/43896) | merged | Correct model layer aliasing for Bert style models | `vllm/model_executor/models/modernbert.py` |
| 2026-08-20 | [#53106](https://github.com/vllm-project/vllm/pull/53106) | merged | Reduce `AutoWeightsLoader` kwargs | `vllm/model_executor/models/modernbert.py` |
| 2026-08-24 | [#53101](https://github.com/vllm-project/vllm/pull/53101) | merged | [Model] Add FP8 quantization support for ModernBERT | `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`, `vllm/model_executor/models/modernbert.py` |
| 2026-08-25 | [#53589](https://github.com/vllm-project/vllm/pull/53589) | merged | [ROCm][CI] Skip ModernBERT FP8 MTEB test when no FP8 ScaledMM kernel exists | `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` |
| 2026-09-16 | [#57148](https://github.com/vllm-project/vllm/pull/57148) | merged | [Model][LoRA] Enable LoRA support for ModernBertModel | `vllm/model_executor/models/modernbert.py` |
| 2026-09-19 | [#57364](https://github.com/vllm-project/vllm/pull/57364) | merged | [CI] Deflake MTEB score tests with per-model mteb_tol and reruns | `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` |
| 2026-09-25 | [#57664](https://github.com/vllm-project/vllm/pull/57664) | merged | [Pooling] Preserve BERT-family heads for raw logits | `vllm/model_executor/models/modernbert.py` |
| 2026-10-09 | [#60623](https://github.com/vllm-project/vllm/pull/60623) | merged | [Chore] Remove vendored code made redundant by Transformers 5.16.1 | `vllm/model_executor/models/modernbert.py` |
| 2026-10-23 | [#63281](https://github.com/vllm-project/vllm/pull/63281) | merged | [XPU][UT] Use W8A8 FP8 linear kernel instead of W8A16 on XPU in modernbert_fp8 unit test | `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` |
| 2026-11-07 | [#64528](https://github.com/vllm-project/vllm/pull/64528) | merged | [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405 | `vllm/model_executor/models/modernbert.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`, `vllm/entrypoints/cohere/serving.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-12-08 | [#68505](https://github.com/vllm-project/vllm/pull/68505) | merged | [Refactor][Quantization] Split FP8 and int8 linear kernels into fp8/ and int8/, drop ScaledMM names | `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`, `vllm/model_executor/kernels/linear/__init__.py`, `vllm/model_executor/kernels/linear/scaled_mm/triton.py` |

## 逐 PR diff 审计卡

### PR #16648 - [Model] support modernbert

- 链接: https://github.com/vllm-project/vllm/pull/16648
- 状态/时间: merged / 2025-04-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `ee378f3d49f1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+335/-0，可读 patch 357 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` added +325/-0 (325 lines); hunks: -0,0 +1,325; symbols: ModernBertEmbeddings, __init__, forward, ModernBertRotaryEmbedding，涉及 `ModernBertEmbeddings, __init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` added +325/-0 (325 lines); hunks: -0,0 +1,325; symbols: ModernBertEmbeddings, __init__, forward, ModernBertRotaryEmbedding
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -0,0 +1,325 @@
+# SPDX-License-Identifier: Apache-2.0
+from typing import Iterable, Optional, Set, Tuple
+import torch
+from torch import nn
+from transformers import ModernBertConfig
+from vllm.attention import Attention, AttentionType
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` added +325/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17986 - [New Model]: support GTE NewModel

- 链接: https://github.com/vllm-project/vllm/pull/17986
- 状态/时间: merged / 2025-05-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `63ad6222332c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+279/-32，可读 patch 558 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +3/-0 (3 lines); hunks: -230,9 +230,12 @@ def load_weights(self, weights: Iterable[Tuple[str,; symbols: load_weights, forward，涉及 `load_weights, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +3/-0 (3 lines); hunks: -230,9 +230,12 @@ def load_weights(self, weights: Iterable[Tuple[str,; symbols: load_weights, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -230,9 +230,12 @@ def load_weights(self, weights: Iterable[Tuple[str,
+        positions: Optional[torch.Tensor] = None,
+        intermediate_tensors: Optional[IntermediateTensors] = None,
+        position_ids = positions if positions is not None else position_ids
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18132 - Update deprecated type hinting in `models`

- 链接: https://github.com/vllm-project/vllm/pull/18132
- 状态/时间: merged / 2025-05-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `26d041930978`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 130 个文件，+971/-901，可读 patch 6237 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +6/-5 (11 lines); hunks: -1,5 +1,6; -212,11 +213,11 @@ def __init__(; symbols: __init__, load_weights，涉及 `__init__, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +6/-5 (11 lines); hunks: -1,5 +1,6; -212,11 +213,11 @@ def __init__(; symbols: __init__, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -1,5 +1,6 @@
-from typing import Iterable, Optional, Set, Tuple
+from collections.abc import Iterable
+from typing import Optional
@@ -212,11 +213,11 @@ def __init__(
-    def load_weights(self, weights: Iterable[Tuple[str,
-                                                   torch.Tensor]]) -> Set[str]:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +6/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18838 - Prevent the cross-encoder logic from being applied to classification tasks

- 链接: https://github.com/vllm-project/vllm/pull/18838
- 状态/时间: merged / 2025-05-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `515b413ebf8f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+40/-24，可读 patch 143 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +4/-3 (7 lines); hunks: -12,7 +12,7; -278,8 +278,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, load_weights，涉及 `__init__, load_weights`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +4/-3 (7 lines); hunks: -12,7 +12,7; -278,8 +278,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -12,7 +12,7 @@
-from vllm.model_executor.layers.pooler import CrossEncodingPooler
+from vllm.model_executor.layers.pooler import ClassifierPooler
@@ -278,8 +278,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self._pooler = CrossEncodingPooler(config, self.classifier,
-                                           ModernBertPooler(config))
+        self._pooler = ClassifierPooler(vllm_config.model_config,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +4/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19100 - [Misc] Add SPDX-FileCopyrightText

- 链接: https://github.com/vllm-project/vllm/pull/19100
- 状态/时间: merged / 2025-06-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `02f0c7b22042`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1432 个文件，+1441/-6，可读 patch 8631 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +1/-0 (1 lines); hunks: -1,4 +1,5
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #16188 - Support embedding models in V1

- 链接: https://github.com/vllm-project/vllm/pull/16188
- 状态/时间: merged / 2025-06-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `799397ee4f57`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+895/-287，可读 patch 2509 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +3/-2 (5 lines); hunks: -21,7 +21,7; -270,7 +270,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, ModernBertForSequenceClassification, __init__，涉及 `forward, ModernBertForSequenceClassification, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +3/-2 (5 lines); hunks: -21,7 +21,7; -270,7 +270,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, ModernBertForSequenceClassification, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -21,7 +21,7 @@
-from .interfaces import SupportsCrossEncoding
+from .interfaces import SupportsCrossEncoding, SupportsV0Only
@@ -270,7 +270,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-class ModernBertForSequenceClassification(nn.Module, SupportsCrossEncoding):
+class ModernBertForSequenceClassification(nn.Module, SupportsV0Only,
+                                          SupportsCrossEncoding):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20067 - [Fix] Support cls pooling in ModernBertPooler

- 链接: https://github.com/vllm-project/vllm/pull/20067
- 状态/时间: merged / 2025-06-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `23a04e08958e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+8/-1，可读 patch 23 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +8/-1 (9 lines); hunks: -258,14 +258,21 @@ def __init__(self, config: ModernBertConfig):; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +8/-1 (9 lines); hunks: -258,14 +258,21 @@ def __init__(self, config: ModernBertConfig):; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -258,14 +258,21 @@ def __init__(self, config: ModernBertConfig):
+        self.pooling_type = config.classifier_pooling
-        pooled_output = pooled_output.mean(dim=0, keepdim=False)
+        if self.pooling_type == "mean":
+            pooled_output = pooled_output.mean(dim=0, keepdim=False)
+        elif self.pooling_type == "cls":
+            pooled_output = pooled_output[0, :]
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +8/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20927 - [Model] Consolidate pooler implementations

- 链接: https://github.com/vllm-project/vllm/pull/20927
- 状态/时间: merged / 2025-07-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `1c3198b6c4e5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+553/-367，可读 patch 1273 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +18/-15 (33 lines); hunks: -1,7 +1,7; -13,7 +13,8; symbols: forward, ModernBertPooler, __init__，涉及 `forward, ModernBertPooler, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +18/-15 (33 lines); hunks: -1,7 +1,7; -13,7 +13,8; symbols: forward, ModernBertPooler, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -1,7 +1,7 @@
-from typing import Optional
+from typing import Optional, Union
@@ -13,7 +13,8 @@
-from vllm.model_executor.layers.pooler import ClassifierPooler
+from vllm.model_executor.layers.pooler import (BasePooler, ClassifierPooler,
+                                               PoolingMethod, PoolingType)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +18/-15
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21058 - [Model] Update pooling model interface

- 链接: https://github.com/vllm-project/vllm/pull/21058
- 状态/时间: merged / 2025-07-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `90bd2ab6e3eb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+247/-345，可读 patch 1411 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +12/-12 (24 lines); hunks: -13,14 +13,16; -253,7 +255,7 @@ def forward(; symbols: forward, ModernBertPooler, __init__，涉及 `forward, ModernBertPooler, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +12/-12 (24 lines); hunks: -13,14 +13,16; -253,7 +255,7 @@ def forward(; symbols: forward, ModernBertPooler, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -13,14 +13,16 @@
-from vllm.model_executor.layers.pooler import (BasePooler, ClassifierPooler,
-                                               PoolingMethod, PoolingType)
+from vllm.model_executor.layers.pooler import (ClassifierPooler, Pooler,
+                                               PoolingMethod, PoolingTask,
+                                               PoolingType)
-from vllm.sequence import IntermediateTensors, PoolerOutput
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +12/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21128 - [Core] Set pooling params based on task and model

- 链接: https://github.com/vllm-project/vllm/pull/21128
- 状态/时间: merged / 2025-07-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `45badd05d042`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+498/-230，可读 patch 1570 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +8/-4 (12 lines); hunks: -14,14 +14,15; -270,8 +271,11 @@ def __init__(self, config: ModernBertConfig):; symbols: __init__, get_pooling_params, get_pooling_updates, forward，涉及 `__init__, get_pooling_params, get_pooling_updates`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +8/-4 (12 lines); hunks: -14,14 +14,15; -270,8 +271,11 @@ def __init__(self, config: ModernBertConfig):; symbols: __init__, get_pooling_params, get_pooling_updates, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -14,14 +14,15 @@
-                                               PoolingMethod, PoolingTask,
+                                               PoolingMethod,
+                                               PoolingParamsUpdate,
-from vllm.pooling_params import PoolingParams
+from vllm.pooling_params import PoolingTask
@@ -270,8 +271,11 @@ def __init__(self, config: ModernBertConfig):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +8/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21227 - [Model][1/N] Support multiple poolers at model level

- 链接: https://github.com/vllm-project/vllm/pull/21227
- 状态/时间: merged / 2025-07-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `042af0c8d3f0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+550/-414，可读 patch 1581 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +38/-12 (50 lines); hunks: -1,6 +1,6; -13,7 +13,8; symbols: __init__, get_pooling_updates, get_supported_tasks, _head，涉及 `__init__, get_pooling_updates, get_supported_tasks`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +38/-12 (50 lines); hunks: -1,6 +1,6; -13,7 +13,8; symbols: __init__, get_pooling_updates, get_supported_tasks, _head
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -1,6 +1,6 @@
-from collections.abc import Iterable
+from collections.abc import Iterable, Set
@@ -13,7 +13,8 @@
-from vllm.model_executor.layers.pooler import (ClassifierPooler, Pooler,
+from vllm.model_executor.layers.pooler import (ClassifierPooler,
+                                               DispatchPooler, Pooler,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +38/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21585 - [V1] Get supported tasks from model runner instead of model config

- 链接: https://github.com/vllm-project/vllm/pull/21585
- 状态/时间: merged / 2025-07-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `46d81d69511a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+200/-54，可读 patch 651 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +1/-1 (2 lines); hunks: -23,8 +23,8。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +1/-1 (2 lines); hunks: -23,8 +23,8
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -23,8 +23,8 @@
-from vllm.pooling_params import PoolingTask
+from vllm.tasks import PoolingTask
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21747 - [Model][CI] Let more pooling models support v1

- 链接: https://github.com/vllm-project/vllm/pull/21747
- 状态/时间: merged / 2025-07-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `2836dd73f130`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+14/-48，可读 patch 183 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +0/-2 (2 lines); hunks: -8,7 +8,6; -200,7 +199,6 @@ def forward(; symbols: forward, ModernBertModel，涉及 `forward, ModernBertModel`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +0/-2 (2 lines); hunks: -8,7 +8,6; -200,7 +199,6 @@ def forward(; symbols: forward, ModernBertModel
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -8,7 +8,6 @@
-from vllm.compilation.decorators import support_torch_compile
@@ -200,7 +199,6 @@ def forward(
-@support_torch_compile
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21901 - [Bugfix] Fix ModernBert cuda graph capturing in v1

- 链接: https://github.com/vllm-project/vllm/pull/21901
- 状态/时间: merged / 2025-08-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `429e4e2d420f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+39/-42，可读 patch 215 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +11/-11 (22 lines); hunks: -8,6 +8,7; -46,7 +47,7 @@ def forward(; symbols: forward, __init__，涉及 `forward, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +11/-11 (22 lines); hunks: -8,6 +8,7; -46,7 +47,7 @@ def forward(; symbols: forward, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -8,6 +8,7 @@
+from vllm.compilation.decorators import support_torch_compile
@@ -46,7 +47,7 @@ def forward(
-        if inputs_embeds:
+        if inputs_embeds is not None:
@@ -117,7 +118,7 @@ def __init__(self,
-        position_ids: Optional[torch.LongTensor] = None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +11/-11
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20930 - [Model] Pooling models default to using chunked prefill & prefix caching if supported.

- 链接: https://github.com/vllm-project/vllm/pull/20930
- 状态/时间: merged / 2025-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `84cf78acee1e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+452/-261，可读 patch 1144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +4/-2 (6 lines); hunks: -26,7 +26,8; -201,6 +202,7 @@ def forward(; symbols: forward, ModernBertModel, __init__, ModernBertForSequenceClassification，涉及 `forward, ModernBertModel, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +4/-2 (6 lines); hunks: -26,7 +26,8; -201,6 +202,7 @@ def forward(; symbols: forward, ModernBertModel, __init__, ModernBertForSequenceClassification
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -26,7 +26,8 @@
-from .interfaces import SupportsCrossEncoding, SupportsV0Only
+from .interfaces import (SupportsCrossEncoding, SupportsV0Only,
+                         default_pooling_type)
@@ -201,6 +202,7 @@ def forward(
+@default_pooling_type("CLS")
@@ -264,7 +266,6 @@ def __init__(self, config: ModernBertConfig):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22637 - [Bugfix] Fix ModernBert load & Enable sliding window attention for bidirectional attention.

- 链接: https://github.com/vllm-project/vllm/pull/22637
- 状态/时间: merged / 2025-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `6d729c43fbaf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+101/-59，可读 patch 304 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +15/-16 (31 lines); hunks: -26,8 +26,7; -93,16 +92,14 @@ def __init__(self,; symbols: __init__, get_pooling_updates, _head, forward，涉及 `__init__, get_pooling_updates, _head`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +15/-16 (31 lines); hunks: -26,8 +26,7; -93,16 +92,14 @@ def __init__(self,; symbols: __init__, get_pooling_updates, _head, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -26,8 +26,7 @@
-from .interfaces import (SupportsCrossEncoding, SupportsV0Only,
-                         default_pooling_type)
+from .interfaces import SupportsCrossEncoding, default_pooling_type
@@ -93,16 +92,14 @@ def __init__(self,
+        sliding_window = None
-            self.local_attention = (config.local_attention // 2,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +15/-16
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23154 - [Attention] Refactor AttentionMetadata Preparation for Encoder-only Models

- 链接: https://github.com/vllm-project/vllm/pull/23154
- 状态/时间: merged / 2025-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `17373dcd93ca`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+227/-215，可读 patch 682 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +7/-7 (14 lines); hunks: -7,7 +7,7; -104,12 +104,12 @@ def __init__(self,; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +7/-7 (14 lines); hunks: -7,7 +7,7; -104,12 +104,12 @@ def __init__(self,; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -7,7 +7,7 @@
-from vllm.attention import Attention, AttentionType
+from vllm.attention.layers.encoder_only_attention import EncoderOnlyAttention
@@ -104,12 +104,12 @@ def __init__(self,
-        self.attn = Attention(self.num_heads,
-                              self.head_dim,
-                              self.scaling,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +7/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23736 - [Model] Explicit `default_pooling_type` interface

- 链接: https://github.com/vllm-project/vllm/pull/23736
- 状态/时间: merged / 2025-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `5eeef1b90852`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+51/-33，可读 patch 186 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +2/-1 (3 lines); hunks: -26,7 +26,8。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +2/-1 (3 lines); hunks: -26,7 +26,8
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -26,7 +26,8 @@
-from .interfaces import SupportsCrossEncoding, default_pooling_type
+from .interfaces import SupportsCrossEncoding
+from .interfaces_base import default_pooling_type
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23434 - [V0 Deprecation] Remove pooling model support in V0

- 链接: https://github.com/vllm-project/vllm/pull/23434
- 状态/时间: merged / 2025-08-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `2554b27baa58`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+99/-808，可读 patch 1666 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +1/-1 (2 lines); hunks: -22,9 +22,9。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +1/-1 (2 lines); hunks: -22,9 +22,9
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -22,9 +22,9 @@
-from vllm.model_executor.pooling_metadata import PoolingMetadata
+from vllm.v1.pool.metadata import PoolingMetadata
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23810 - [Model] Systematic support for fp32 head, pooling models part

- 链接: https://github.com/vllm-project/vllm/pull/23810
- 状态/时间: merged / 2025-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `19332c0479bb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+166/-61，可读 patch 557 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +3/-1 (4 lines); hunks: -306,7 +306,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +3/-1 (4 lines); hunks: -306,7 +306,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -306,7 +306,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
+        self.classifier = nn.Linear(config.hidden_size,
+                                    config.num_labels,
+                                    dtype=vllm_config.model_config.head_dtype)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #16229 - [Bugfix] Merge MM embeddings by index instead of token IDs

- 链接: https://github.com/vllm-project/vllm/pull/16229
- 状态/时间: merged / 2025-09-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `27d7638b9476`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 80 个文件，+965/-1138，可读 patch 3818 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +9/-0 (9 lines); hunks: -43,6 +43,9 @@ def __init__(self, config: ModernBertConfig):; -220,6 +223,9 @@ def __init__(; symbols: __init__, get_input_embeddings, forward，涉及 `__init__, get_input_embeddings, forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +9/-0 (9 lines); hunks: -43,6 +43,9 @@ def __init__(self, config: ModernBertConfig):; -220,6 +223,9 @@ def __init__(; symbols: __init__, get_input_embeddings, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -43,6 +43,9 @@ def __init__(self, config: ModernBertConfig):
+    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+        return self.tok_embeddings(input_ids)
@@ -220,6 +223,9 @@ def __init__(
+    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+        return self.embeddings.get_input_embeddings(input_ids)
@@ -333,6 +339,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +9/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26247 - Convert formatting to use `ruff` instead of `yapf` + `isort`

- 链接: https://github.com/vllm-project/vllm/pull/26247
- 状态/时间: merged / 2025-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `d6953beb91da`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1508 个文件，+83935/-68959，可读 patch 272044 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +104/-106 (210 lines); hunks: -11,16 +11,17; -32,16 +33,15; symbols: ModernBertEmbeddings, __init__, get_input_embeddings, forward，涉及 `ModernBertEmbeddings, __init__, get_input_embeddings`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +104/-106 (210 lines); hunks: -11,16 +11,17; -32,16 +33,15; symbols: ModernBertEmbeddings, __init__, get_input_embeddings, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -11,16 +11,17 @@
-from vllm.model_executor.layers.linear import (QKVParallelLinear,
-                                               RowParallelLinear)
-from vllm.model_executor.layers.pooler import (ClassifierPooler,
-                                               DispatchPooler, Pooler,
-                                               PoolingMethod,
-                                               PoolingParamsUpdate,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +104/-106
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26340 - [Model] Add support for ModernBertForTokenClassification

- 链接: https://github.com/vllm-project/vllm/pull/26340
- 状态/时间: merged / 2025-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `6f59beaf0b1f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+112/-2，可读 patch 160 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +72/-1 (73 lines); hunks: -6,6 +6,7; -29,7 +30,7; symbols: ModernBertEmbeddings, forward, ModernBertPredictionHead, __init__，涉及 `ModernBertEmbeddings, forward, ModernBertPredictionHead`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +72/-1 (73 lines); hunks: -6,6 +6,7; -29,7 +30,7; symbols: ModernBertEmbeddings, forward, ModernBertPredictionHead, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -6,6 +6,7 @@
+from transformers.activations import ACT2FN
@@ -29,7 +30,7 @@
-from .utils import WeightsMapper, maybe_prefix
+from .utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
@@ -379,3 +380,73 @@ def forward(
+class ModernBertPredictionHead(nn.Module):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +72/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26633 - Update `Optional[x]` -> `x | None` and `Union[x, y]` to `x | y`

- 链接: https://github.com/vllm-project/vllm/pull/26633
- 状态/时间: merged / 2025-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `8fcaaf6a165e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 944 个文件，+9491/-10122，可读 patch 61484 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +13/-14 (27 lines); hunks: -1,7 +1,6; -50,7 +49,7 @@ def get_input_embeddings(self, input_ids: torch.Tensor) -> tor...; symbols: get_input_embeddings, forward, __init__, ModernBertAttention，涉及 `get_input_embeddings, forward, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +13/-14 (27 lines); hunks: -1,7 +1,6; -50,7 +49,7 @@ def get_input_embeddings(self, input_ids: torch.Tensor) -> tor...; symbols: get_input_embeddings, forward, __init__, ModernBertAttention
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -1,7 +1,6 @@
-from typing import Optional, Union
@@ -50,7 +49,7 @@ def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
-        inputs_embeds: Optional[torch.Tensor] = None,
+        inputs_embeds: torch.Tensor | None = None,
@@ -74,7 +73,7 @@ def __init__(self, config: ModernBertConfig, head_size: int, dim: int, base: flo
-    def __init__(self, config: ModernBertConfig, layer_id: Optional[int] = None):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +13/-14
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25370 - [Model][2/N] Improve all pooling task | Support multi-vector retrieval

- 链接: https://github.com/vllm-project/vllm/pull/25370
- 状态/时间: merged / 2025-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `f54f85129e46`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 41 个文件，+786/-399，可读 patch 1862 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +8/-12 (20 lines); hunks: -322,20 +322,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -421,7 +415,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +8/-12 (20 lines); hunks: -322,20 +322,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -421,7 +415,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -322,20 +322,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-                "encode": Pooler.for_encode(pooler_config),
+                "token_classify": Pooler.for_token_classify(
+                    pooler_config, classifier=self.classifier
+                ),
-                    pooling=self.pooling,
-                    classifier=self.classifier,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +8/-12
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27008 - [Bugfix] Correct LayerNorm epsilon parameter in modernbert.py

- 链接: https://github.com/vllm-project/vllm/pull/27008
- 状态/时间: merged / 2025-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `dcbb3f18715b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-2，可读 patch 15 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +5/-2 (7 lines); hunks: -39,9 +39,12 @@ def __init__(self, config: ModernBertConfig):; symbols: __init__, get_input_embeddings，涉及 `__init__, get_input_embeddings`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +5/-2 (7 lines); hunks: -39,9 +39,12 @@ def __init__(self, config: ModernBertConfig):; symbols: __init__, get_input_embeddings
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -39,9 +39,12 @@ def __init__(self, config: ModernBertConfig):
-        self.norm = nn.LayerNorm(
-            config.hidden_size, eps=config.layer_norm_eps, bias=config.norm_bias
+        eps = (
+            getattr(config, "norm_eps", None)
+            or getattr(config, "layer_norm_eps", None)
+            or 1e-5
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +5/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27583 - Rename clashing method names for vLLM model protocol

- 链接: https://github.com/vllm-project/vllm/pull/27583
- 状态/时间: merged / 2025-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `97d1c99302df`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 164 个文件，+574/-583，可读 patch 4116 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +7/-7 (14 lines); hunks: -46,7 +46,7 @@ def __init__(self, config: ModernBertConfig):; -225,8 +225,8 @@ def __init__(; symbols: __init__, get_input_embeddings, embed_input_ids, forward，涉及 `__init__, get_input_embeddings, embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +7/-7 (14 lines); hunks: -46,7 +46,7 @@ def __init__(self, config: ModernBertConfig):; -225,8 +225,8 @@ def __init__(; symbols: __init__, get_input_embeddings, embed_input_ids, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -46,7 +46,7 @@ def __init__(self, config: ModernBertConfig):
-    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
@@ -225,8 +225,8 @@ def __init__(
-    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
-        return self.embeddings.get_input_embeddings(input_ids)
+    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +7/-7
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26623 - Improve enable chunked_prefill & prefix_caching logic.

- 链接: https://github.com/vllm-project/vllm/pull/26623
- 状态/时间: merged / 2025-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `f4b76056ee5c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+456/-133，可读 patch 796 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +2/-1 (3 lines); hunks: -28,7 +28,7; -396,6 +396,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, ModernBertForTokenClassification，涉及 `forward, ModernBertForTokenClassification`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +2/-1 (3 lines); hunks: -28,7 +28,7; -396,6 +396,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, ModernBertForTokenClassification
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -28,7 +28,7 @@
-from .interfaces_base import default_pooling_type
+from .interfaces_base import attn_type, default_pooling_type
@@ -396,6 +396,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+@attn_type("encoder_only")
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29802 - Fix some Transformers nightly tests

- 链接: https://github.com/vllm-project/vllm/pull/29802
- 状态/时间: merged / 2025-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `f5b0846ba0aa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+29/-28，可读 patch 93 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +27/-26 (53 lines); hunks: -20,7 +20,7; -62,19 +62,6 @@ def forward(; symbols: forward, ModernBertRotaryEmbedding, __init__, ModernBertAttention，涉及 `forward, ModernBertRotaryEmbedding, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +27/-26 (53 lines); hunks: -20,7 +20,7; -62,19 +62,6 @@ def forward(; symbols: forward, ModernBertRotaryEmbedding, __init__, ModernBertAttention
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -20,7 +20,7 @@
-from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
+from vllm.model_executor.layers.rotary_embedding import get_rope
@@ -62,19 +62,6 @@ def forward(
-class ModernBertRotaryEmbedding(RotaryEmbedding):
-    def __init__(self, config: ModernBertConfig, head_size: int, dim: int, base: float):
-        super().__init__(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +27/-26
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30389 - Standardise `get_rope` to use `rope_parameters["partial_rotary_factor"]`, not `rotary_dim`

- 链接: https://github.com/vllm-project/vllm/pull/30389
- 状态/时间: merged / 2025-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `cf3eacfe58fa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 83 个文件，+238/-292，可读 patch 1379 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +0/-1 (1 lines); hunks: -105,7 +105,6 @@ def __init__(self, config: ModernBertConfig, layer_id: int |...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +0/-1 (1 lines); hunks: -105,7 +105,6 @@ def __init__(self, config: ModernBertConfig, layer_id: int |...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -105,7 +105,6 @@ def __init__(self, config: ModernBertConfig, layer_id: int | None = None):
-            rotary_dim=self.head_dim,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31669 - [Misc][Model][Refactor] Pass the prefix into Linear layers

- 链接: https://github.com/vllm-project/vllm/pull/31669
- 状态/时间: merged / 2026-01-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `5708297e4e7f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+181/-40，可读 patch 753 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +25/-8 (33 lines); hunks: -63,7 +63,9 @@ def forward(; -80,6 +82,7 @@ def __init__(self, config: ModernBertConfig, layer_id: int | N...; symbols: forward, ModernBertAttention, __init__，涉及 `forward, ModernBertAttention, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +25/-8 (33 lines); hunks: -63,7 +63,9 @@ def forward(; -80,6 +82,7 @@ def __init__(self, config: ModernBertConfig, layer_id: int | N...; symbols: forward, ModernBertAttention, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -63,7 +63,9 @@ def forward(
-    def __init__(self, config: ModernBertConfig, layer_id: int | None = None):
+    def __init__(
+        self, config: ModernBertConfig, layer_id: int | None = None, prefix: str = ""
+    ):
@@ -80,6 +82,7 @@ def __init__(self, config: ModernBertConfig, layer_id: int | None = None):
+            prefix=f"{prefix}.Wqkv",
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +25/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31897 - [Refactor] Clean up pooler modules

- 链接: https://github.com/vllm-project/vllm/pull/31897
- 状态/时间: merged / 2026-01-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `b7036c87a13b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+167/-120，可读 patch 656 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +18/-13 (31 lines); hunks: -19,12 +19,15; -300,23 +303,25 @@ def get_supported_tasks(self) -> Set[PoolingTask]:; symbols: get_supported_tasks, get_pooling_updates, _head, forward，涉及 `get_supported_tasks, get_pooling_updates, _head`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +18/-13 (31 lines); hunks: -19,12 +19,15; -300,23 +303,25 @@ def get_supported_tasks(self) -> Set[PoolingTask]:; symbols: get_supported_tasks, get_pooling_updates, _head, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -19,12 +19,15 @@
+    TokenPoolerHeadOutput,
+    TokenPoolingMethodOutput,
+from vllm.v1.outputs import TokenPoolerOutput
@@ -300,23 +303,25 @@ def get_supported_tasks(self) -> Set[PoolingTask]:
-    def _head(self, pooled_output: torch.Tensor):
-        pooled_output = pooled_output.to(self.dense.weight.dtype)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +18/-13
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31951 - [Chore] Further cleanup pooler

- 链接: https://github.com/vllm-project/vllm/pull/31951
- 状态/时间: merged / 2026-01-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `d1b6fe007f1f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+47/-62，可读 patch 320 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +1/-2 (3 lines); hunks: -18,7 +18,6; -287,7 +286,7 @@ class ModernBertPooler(Pooler):; symbols: ModernBertPooler, __init__，涉及 `ModernBertPooler, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +1/-2 (3 lines); hunks: -18,7 +18,6; -287,7 +286,7 @@ class ModernBertPooler(Pooler):; symbols: ModernBertPooler, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -18,7 +18,6 @@
-    PoolingType,
@@ -287,7 +286,7 @@ class ModernBertPooler(Pooler):
-        pooling_type = PoolingType[config.classifier_pooling.upper()]
+        pooling_type = config.classifier_pooling.upper()
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31973 - [Model] Reorganize pooling layers

- 链接: https://github.com/vllm-project/vllm/pull/31973
- 状态/时间: merged / 2026-01-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `c8ed39b9dd8e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+1290/-1143，可读 patch 2875 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +20/-51 (71 lines); hunks: -1,6 +1,6; -12,21 +12,18; symbols: forward, ModernBertPooler, __init__，涉及 `forward, ModernBertPooler, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +20/-51 (71 lines); hunks: -1,6 +1,6; -12,21 +12,18; symbols: forward, ModernBertPooler, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -1,6 +1,6 @@
-from collections.abc import Iterable, Set
+from collections.abc import Iterable
@@ -12,21 +12,18 @@
-from vllm.model_executor.layers.pooler import (
-    ClassifierPooler,
-    DispatchPooler,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +20/-51
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31916 - [1/N][Attention] Restructure attention: move files

- 链接: https://github.com/vllm-project/vllm/pull/31916
- 状态/时间: merged / 2026-01-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `2612ba9285d8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 195 个文件，+425/-395，可读 patch 3157 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +3/-1 (4 lines); hunks: -7,10 +7,12。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +3/-1 (4 lines); hunks: -7,10 +7,12
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -7,10 +7,12 @@
-from vllm.attention.layers.encoder_only_attention import EncoderOnlyAttention
+from vllm.model_executor.layers.attention.encoder_only_attention import (
+    EncoderOnlyAttention,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32026 - [Refactor] Separate sequence and token pooling types

- 链接: https://github.com/vllm-project/vllm/pull/32026
- 状态/时间: merged / 2026-01-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `583a90e0055f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+324/-204，可读 patch 1480 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +3/-3 (6 lines); hunks: -219,7 +219,7 @@ def forward(; -306,7 +306,7 @@ def head(; symbols: forward, ModernBertModel, head, ModernBertForSequenceClassification，涉及 `forward, ModernBertModel, head`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +3/-3 (6 lines); hunks: -219,7 +219,7 @@ def forward(; -306,7 +306,7 @@ def head(; symbols: forward, ModernBertModel, head, ModernBertForSequenceClassification
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -219,7 +219,7 @@ def forward(
-@default_pooling_type("CLS")
+@default_pooling_type(seq_pooling_type="CLS")
@@ -306,7 +306,7 @@ def head(
-@default_pooling_type("CLS")
+@default_pooling_type(seq_pooling_type="CLS")
@@ -393,7 +393,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32119 - [Model] Avoid hardcoding pooling type

- 链接: https://github.com/vllm-project/vllm/pull/32119
- 状态/时间: merged / 2026-01-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `9101dc756c14`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+47/-22，可读 patch 233 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +12/-4 (16 lines); hunks: -8,7 +8,7; -282,9 +282,14 @@ def forward(; symbols: forward, ModernBertPooler, __init__, ModernBertForSequenceClassification，涉及 `forward, ModernBertPooler, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +12/-4 (16 lines); hunks: -8,7 +8,7; -282,9 +282,14 @@ def forward(; symbols: forward, ModernBertPooler, __init__, ModernBertForSequenceClassification
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -8,7 +8,7 @@
-from vllm.config import VllmConfig
+from vllm.config import PoolerConfig, VllmConfig
@@ -282,9 +282,14 @@ def forward(
-    def __init__(self, config: ModernBertConfig):
+    def __init__(self, config: ModernBertConfig, pooler_config: PoolerConfig):
+        hf_pooling_type = config.classifier_pooling.upper()
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +12/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32148 - [Model] Standardize pooling heads

- 链接: https://github.com/vllm-project/vllm/pull/32148
- 状态/时间: merged / 2026-01-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `8863c2b25c84`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+182/-149，可读 patch 630 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +25/-19 (44 lines); hunks: -8,25 +8,24; -282,35 +281,42 @@ def forward(; symbols: forward, ModernBertPooler, __init__, head，涉及 `forward, ModernBertPooler, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +25/-19 (44 lines); hunks: -8,25 +8,24; -282,35 +281,42 @@ def forward(; symbols: forward, ModernBertPooler, __init__, head
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -8,25 +8,24 @@
-from vllm.config import PoolerConfig, VllmConfig
+from vllm.config import ModelConfig, VllmConfig
+from vllm.model_executor.layers.pooler.activations import LambdaPoolerActivation
+    EmbeddingPoolerHead,
-    SequencePoolerHeadOutput,
-    SequencePoolingMethodOutput,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +25/-19
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32243 - [Bugfix] Replace `PoolingParams.normalize` with `use_activation`

- 链接: https://github.com/vllm-project/vllm/pull/32243
- 状态/时间: merged / 2026-01-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `232214b2aece`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 21 个文件，+68/-70，可读 patch 475 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +2/-1 (3 lines); hunks: -309,12 +309,13 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +2/-1 (3 lines); hunks: -309,12 +309,13 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -309,12 +309,13 @@ def __init__(self, model_config: ModelConfig):
+            dtype=head_dtype,
-            projector=lambda x: self.dense(x),
+            projector=lambda x: self.dense(x),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33063 - [Chore] Update type annotation of `input_ids` in model forward

- 链接: https://github.com/vllm-project/vllm/pull/33063
- 状态/时间: merged / 2026-01-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `dcd80206b7a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 164 个文件，+243/-241，可读 patch 2158 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +4/-5 (9 lines); hunks: -54,12 +54,11 @@ def forward(; symbols: forward, ModernBertAttention，涉及 `forward, ModernBertAttention`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +4/-5 (9 lines); hunks: -54,12 +54,11 @@ def forward(; symbols: forward, ModernBertAttention
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -54,12 +54,11 @@ def forward(
-        if inputs_embeds is not None:
-            return self.norm(inputs_embeds)
-        else:
+        if inputs_embeds is None:
-            embeddings = self.norm(inputs_embeds)
-            return embeddings
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +4/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32064 - [5/N][Attention] Finish eliminating `vllm/attention` folder

- 链接: https://github.com/vllm-project/vllm/pull/32064
- 状态/时间: merged / 2026-01-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `a608b4c6c2b9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 151 个文件，+585/-527，可读 patch 2850 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -10,7 +10,7 @@
-from vllm.model_executor.layers.attention.encoder_only_attention import (
+from vllm.model_executor.layers.attention import (
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44040 - [ROCm][CI] Stabilize ModernBERT token-classification parity against Hugging Face

- 链接: https://github.com/vllm-project/vllm/pull/44040
- 状态/时间: merged / 2026-06-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `b6971198008e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+21/-6，可读 patch 86 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +21/-6 (27 lines); hunks: -63,7 +63,11 @@ def forward(; -90,11 +94,13 @@ def __init__(; symbols: forward, ModernBertAttention, __init__，涉及 `forward, ModernBertAttention, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +21/-6 (27 lines); hunks: -63,7 +63,11 @@ def forward(; -90,11 +94,13 @@ def __init__(; symbols: forward, ModernBertAttention, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -63,7 +63,11 @@ def forward(
-        self, config: ModernBertConfig, layer_id: int | None = None, prefix: str = ""
+        self,
+        config: ModernBertConfig,
+        layer_id: int | None = None,
+        prefix: str = "",
+        dtype: torch.dtype | None = None,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +21/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43896 - Correct model layer aliasing for Bert style models

- 链接: https://github.com/vllm-project/vllm/pull/43896
- 状态/时间: merged / 2026-07-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `cac3e70cd4f5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+9/-4，可读 patch 41 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +7/-1 (8 lines); hunks: -237,7 +237,11 @@ def forward(; -266,6 +270,8 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: forward, ModernBertModel, __init__, load_weights，涉及 `forward, ModernBertModel, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +7/-1 (8 lines); hunks: -237,7 +237,11 @@ def forward(; -266,6 +270,8 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: forward, ModernBertModel, __init__, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -237,7 +237,11 @@ def forward(
-        orig_to_new_prefix={"layers.": "encoder_layer.layers."}
+        orig_to_new_prefix={
+            "model.layers.": "encoder_layer.layers.",
+            "layers.": "encoder_layer.layers.",
+            "model.": "",
+        }
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +7/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53106 - Reduce `AutoWeightsLoader` kwargs

- 链接: https://github.com/vllm-project/vllm/pull/53106
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `1fe3a1571ac6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 84 个文件，+578/-569，可读 patch 2465 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +4/-2 (6 lines); hunks: -434,6 +434,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; -456,8 +458,8 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: forward, ModernBertForTokenClassification, __init__, embed_input_ids，涉及 `forward, ModernBertForTokenClassification, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +4/-2 (6 lines); hunks: -434,6 +434,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; -456,8 +458,8 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: forward, ModernBertForTokenClassification, __init__, embed_input_ids
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -434,6 +434,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"drop": None})
@@ -456,8 +458,8 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        loader = AutoWeightsLoader(self, skip_prefixes=["drop"])
-        loaded_params = loader.load_weights(weights)
+        loader = AutoWeightsLoader(self)
+        loaded_params = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53101 - [Model] Add FP8 quantization support for ModernBERT

- 链接: https://github.com/vllm-project/vllm/pull/53101
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`, `vllm/model_executor/models/modernbert.py`；关联提交 `e8888b2d68bd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+96/-6，可读 patch 203 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` added +59/-0 (59 lines); hunks: -0,0 +1,59; symbols: _assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb, check_online_fp8，涉及 `_assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb, check_online_fp8`；`vllm/model_executor/models/modernbert.py` modified +33/-6 (39 lines); hunks: -13,7 +13,11; -22,6 +26,7; symbols: __init__, forward, ModernBertMLP，涉及 `__init__, forward, ModernBertMLP`。
- 代码 diff 细节:
  - `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` added +59/-0 (59 lines); hunks: -0,0 +1,59; symbols: _assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb, check_online_fp8
  - `vllm/model_executor/models/modernbert.py` modified +33/-6 (39 lines); hunks: -13,7 +13,11; -22,6 +26,7; symbols: __init__, forward, ModernBertMLP
- 关键代码摘录:

```diff
diff -- tests/models/language/pooling_mteb_test/test_modernbert_fp8.py
@@ -0,0 +1,59 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from tests.models.utils import EmbedModelInfo
+from tests.quantization.utils import is_quant_method_supported
+from .mteb_embed_utils import mteb_test_embed_models
diff -- vllm/model_executor/models/modernbert.py
@@ -13,7 +13,11 @@
-from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
+from vllm.model_executor.layers.linear import (
+    MergedColumnParallelLinear,
+    QKVParallelLinear,
+    RowParallelLinear,
+)
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` added +59/-0
  - runtime: `vllm/model_executor/models/modernbert.py` modified +33/-6
- 验证与风险: 选中的变更文件包含测试 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53589 - [ROCm][CI] Skip ModernBERT FP8 MTEB test when no FP8 ScaledMM kernel exists

- 链接: https://github.com/vllm-project/vllm/pull/53589
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；关联提交 `d9fbe526c078`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+33/-14，可读 patch 78 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +20/-2 (22 lines); hunks: -5,9 +5,27; -39,8 +57,8 @@ def _assert_modernbert_online_fp8(model) -> None:; symbols: _fp8_scaled_mm_unsupported, _assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb，涉及 `_fp8_scaled_mm_unsupported, _assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb`。
- 代码 diff 细节:
  - `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +20/-2 (22 lines); hunks: -5,9 +5,27; -39,8 +57,8 @@ def _assert_modernbert_online_fp8(model) -> None:; symbols: _fp8_scaled_mm_unsupported, _assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb
- 关键代码摘录:

```diff
diff -- tests/models/language/pooling_mteb_test/test_modernbert_fp8.py
@@ -5,9 +5,27 @@
+from vllm.platforms import current_platform
+def _fp8_scaled_mm_unsupported() -> bool:
+    """Whether the ModernBERT online FP8 test should be skipped.
+    ``is_quant_method_supported("fp8")`` returns True on MI250 (gfx90a), but
+    serving a per-tensor FP8 linear layer on ROCm requires CDNA3+ or RDNA4,
+    so treat it as unsupported here.
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +20/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57148 - [Model][LoRA] Enable LoRA support for ModernBertModel

- 链接: https://github.com/vllm-project/vllm/pull/57148
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `ca542ee154e9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+8/-3，可读 patch 39 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +7/-2 (9 lines); hunks: -32,7 +32,7; -262,7 +262,7 @@ def forward(; symbols: forward, ModernBertModel, __init__，涉及 `forward, ModernBertModel, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +7/-2 (9 lines); hunks: -32,7 +32,7; -262,7 +262,7 @@ def forward(; symbols: forward, ModernBertModel, __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -32,7 +32,7 @@
-from .interfaces import SupportsCrossEncoding
+from .interfaces import SupportsCrossEncoding, SupportsLoRA
@@ -262,7 +262,7 @@ def forward(
-class ModernBertModel(nn.Module):
+class ModernBertModel(nn.Module, SupportsLoRA):
@@ -271,6 +271,11 @@ class ModernBertModel(nn.Module):
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +7/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57364 - [CI] Deflake MTEB score tests with per-model mteb_tol and reruns

- 链接: https://github.com/vllm-project/vllm/pull/57364
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；关联提交 `2fd6268e6d75`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+75/-4，可读 patch 469 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +1/-0 (1 lines); hunks: -56,6 +56,7 @@ def _assert_modernbert_online_fp8(model) -> None:; symbols: _assert_modernbert_online_fp8，涉及 `_assert_modernbert_online_fp8`。
- 代码 diff 细节:
  - `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +1/-0 (1 lines); hunks: -56,6 +56,7 @@ def _assert_modernbert_online_fp8(model) -> None:; symbols: _assert_modernbert_online_fp8
- 关键代码摘录:

```diff
diff -- tests/models/language/pooling_mteb_test/test_modernbert_fp8.py
@@ -56,6 +56,7 @@ def _assert_modernbert_online_fp8(model) -> None:
+@pytest.mark.flaky(reruns=2)
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57664 - [Pooling] Preserve BERT-family heads for raw logits

- 链接: https://github.com/vllm-project/vllm/pull/57664
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `6ec2f84e1a42`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+3/-6，可读 patch 40 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +1/-3 (4 lines); hunks: -19,7 +19,6; -367,8 +366,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +1/-3 (4 lines); hunks: -19,7 +19,6; -367,8 +366,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -19,7 +19,6 @@
-from vllm.model_executor.layers.pooler.activations import LambdaPoolerActivation
@@ -367,8 +366,7 @@ def __init__(self, model_config: ModelConfig):
-            projector=lambda x: self.dense(x),
-            activation=LambdaPoolerActivation(lambda x: self.norm(self.act(x))),
+            projector=lambda x: self.norm(self.act(self.dense(x))),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +1/-3
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #60623 - [Chore] Remove vendored code made redundant by Transformers 5.16.1

- 链接: https://github.com/vllm-project/vllm/pull/60623
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `2c99ee933382`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 76 个文件，+719/-3268，可读 patch 5165 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +6/-22 (28 lines); hunks: -94,28 +94,12 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +6/-22 (28 lines); hunks: -94,28 +94,12 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -94,28 +94,12 @@ def __init__(
-        if layer_types := getattr(config, "layer_types", None):
-            # Transformers v5
-            layer_type = layer_types[layer_id]
-            rope_parameters = config.rope_parameters[layer_type]
-            sliding_window: int | None = None
-            if layer_type == "sliding_attention":
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +6/-22
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63281 - [XPU][UT] Use W8A8 FP8 linear kernel instead of W8A16 on XPU in modernbert_fp8 unit test

- 链接: https://github.com/vllm-project/vllm/pull/63281
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；关联提交 `1839702eecea`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+11/-1，可读 patch 30 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +11/-1 (12 lines); hunks: -54,6 +54,12 @@ def _assert_modernbert_online_fp8(model) -> None:; -67,11 +73,15 @@ def test_modernbert_online_fp8_mteb(hf_runner, vllm_runner,...; symbols: _assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb, check_online_fp8，涉及 `_assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb, check_online_fp8`。
- 代码 diff 细节:
  - `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +11/-1 (12 lines); hunks: -54,6 +54,12 @@ def _assert_modernbert_online_fp8(model) -> None:; -67,11 +73,15 @@ def test_modernbert_online_fp8_mteb(hf_runner, vllm_runner,...; symbols: _assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb, check_online_fp8
- 关键代码摘录:

```diff
diff -- tests/models/language/pooling_mteb_test/test_modernbert_fp8.py
@@ -54,6 +54,12 @@ def _assert_modernbert_online_fp8(model) -> None:
+        if current_platform.is_xpu():
+            from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
+                XPUW8A8FP8LinearKernel,
+            )
+            assert isinstance(linear.quant_method.fp8_linear, XPUW8A8FP8LinearKernel)
@@ -67,11 +73,15 @@ def test_modernbert_online_fp8_mteb(hf_runner, vllm_runner, monkeypatch) -> None
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +11/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64528 - [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405

- 链接: https://github.com/vllm-project/vllm/pull/64528
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/modernbert.py`；关联提交 `690364833e80`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 286 个文件，+1345/-954，可读 patch 5976 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/modernbert.py` modified +1/-1 (2 lines); hunks: -238,7 +238,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/modernbert.py` modified +1/-1 (2 lines); hunks: -238,7 +238,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/modernbert.py
@@ -238,7 +238,7 @@ def forward(
-        for i, layer in enumerate(self.layers):
+        for layer in self.layers:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/modernbert.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/modernbert.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- 链接: https://github.com/vllm-project/vllm/pull/65158
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；关联提交 `9b9bd049a736`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1847 个文件，+15690/-15306，可读 patch 84674 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: _fp8_scaled_mm_unsupported，涉及 `_fp8_scaled_mm_unsupported`；`vllm/entrypoints/cohere/serving.py` modified +176/-176 (352 lines); hunks: -4,18 +4,18; -124,8 +124,8; symbols: _sse, _emit, ContentBlockType, _map_finish_reason，涉及 `_sse, _emit, ContentBlockType`；`vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group，涉及 `scratch_layout, peer_bytes, stage_xq`；`vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group，涉及 `scratch_layout, peer_bytes, stage_xq`。
- 代码 diff 细节:
  - `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: _fp8_scaled_mm_unsupported
  - `vllm/entrypoints/cohere/serving.py` modified +176/-176 (352 lines); hunks: -4,18 +4,18; -124,8 +124,8; symbols: _sse, _emit, ContentBlockType, _map_finish_reason
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer.py` modified +82/-82 (164 lines); hunks: -24,7 +24,7; -145,20 +145,20 @@ def load_i32(address):; symbols: load_i32, stride_pages, table_entry, relu_bf16x2
- 关键代码摘录:

```diff
diff -- tests/models/language/pooling_mteb_test/test_modernbert_fp8.py
@@ -13,7 +13,7 @@
-    ``is_quant_method_supported("fp8")`` returns True on MI250 (gfx90a), but
+    `is_quant_method_supported("fp8")` returns True on MI250 (gfx90a), but
diff -- vllm/entrypoints/cohere/serving.py
@@ -4,18 +4,18 @@
-Implements ``POST /cohere/v2/chat`` by translating the incoming Cohere v2 request
-into a standard :class:`ChatCompletionRequest` and delegating to
-:class:`OpenAIServingChat`. The actual prompt rendering is handled by
-vLLM's renderer pipeline (``vllm.renderers``):
-- For Cohere Command-family models, set ``--tokenizer-mode cohere`` and the
-  :class:`vllm.renderers.cohere.CohereRenderer` will template the request
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -6,10 +6,10 @@
-One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S = ``tokens`` rows,
-E routed experts and top-k (``MoeBuild``: the target's 384 / 6, the DSpark
+One launch a layer and rank, `BLOCKS` x `THREADS`, S = `tokens` rows,
+E routed experts and top-k (`MoeBuild`: the target's 384 / 6, the DSpark
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +1/-1
  - runtime: `vllm/entrypoints/cohere/serving.py` modified +176/-176; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142; `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84; `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer.py` modified +82/-82; `vllm/models/kimi_k3/nvidia/ops/dcp_topk_merge/kernels.py` modified +80/-80; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` modified +74/-74
- 验证与风险: 选中的变更文件包含测试 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`, `vllm/model_executor/models/modernbert.py`；关联提交 `1bd28e713bb9`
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

### PR #68505 - [Refactor][Quantization] Split FP8 and int8 linear kernels into fp8/ and int8/, drop ScaledMM names

- 链接: https://github.com/vllm-project/vllm/pull/68505
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；关联提交 `70d00f8b312e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 77 个文件，+1950/-1962，可读 patch 6628 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +4/-4 (8 lines); hunks: -55,17 +55,17 @@ def _assert_modernbert_online_fp8(model) -> None:; symbols: _assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb，涉及 `_assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb`；`vllm/model_executor/kernels/linear/__init__.py` modified +207/-208 (415 lines); hunks: -1,15 +1,9; -22,9 +16,90; symbols: _batch_invariant_fp8_kernel, _resolve_backend_kernels，涉及 `_batch_invariant_fp8_kernel, _resolve_backend_kernels`；`vllm/model_executor/kernels/linear/scaled_mm/triton.py` removed +0/-283 (283 lines); hunks: -1,283 +0,0; symbols: TritonInt8ScaledMMLinearKernel, is_supported, can_implement, process_weights_after_loading，涉及 `TritonInt8ScaledMMLinearKernel, is_supported, can_implement`；`vllm/model_executor/kernels/linear/fp8/cpu.py` renamed +25/-237 (262 lines); hunks: -13,18 +13,14; -40,207 +36,7 @@ def _convert_bias_to_fp32(layer: torch.nn.Module) -> None:; symbols: _convert_bias_to_fp32, CPUInt8ScaledMMLinearKernel, is_supported, can_implement，涉及 `_convert_bias_to_fp32, CPUInt8ScaledMMLinearKernel, is_supported`。
- 代码 diff 细节:
  - `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +4/-4 (8 lines); hunks: -55,17 +55,17 @@ def _assert_modernbert_online_fp8(model) -> None:; symbols: _assert_modernbert_online_fp8, test_modernbert_online_fp8_mteb
  - `vllm/model_executor/kernels/linear/__init__.py` modified +207/-208 (415 lines); hunks: -1,15 +1,9; -22,9 +16,90; symbols: _batch_invariant_fp8_kernel, _resolve_backend_kernels
  - `vllm/model_executor/kernels/linear/scaled_mm/triton.py` removed +0/-283 (283 lines); hunks: -1,283 +0,0; symbols: TritonInt8ScaledMMLinearKernel, is_supported, can_implement, process_weights_after_loading
  - `vllm/model_executor/kernels/linear/fp8/cpu.py` renamed +25/-237 (262 lines); hunks: -13,18 +13,14; -40,207 +36,7 @@ def _convert_bias_to_fp32(layer: torch.nn.Module) -> None:; symbols: _convert_bias_to_fp32, CPUInt8ScaledMMLinearKernel, is_supported, can_implement
  - `vllm/model_executor/kernels/linear/int8/cpu.py` added +219/-0 (219 lines); hunks: -0,0 +1,219; symbols: CPUInt8LinearKernel, is_supported, can_implement, process_weights_after_loading
- 关键代码摘录:

```diff
diff -- tests/models/language/pooling_mteb_test/test_modernbert_fp8.py
@@ -55,17 +55,17 @@ def _assert_modernbert_online_fp8(model) -> None:
-            from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
-                XPUW8A8FP8LinearKernel,
+            from vllm.model_executor.kernels.linear.fp8.xpu import (
+                XPUW8A8Fp8LinearKernel,
-            assert isinstance(linear.quant_method.fp8_linear, XPUW8A8FP8LinearKernel)
+            assert isinstance(linear.quant_method.fp8_linear, XPUW8A8Fp8LinearKernel)
diff -- vllm/model_executor/kernels/linear/__init__.py
@@ -1,15 +1,9 @@
-"""This module re-exports linear kernel implementations to provide a
-stable import interface during an ongoing reorganization. Upcoming
-PRs will remove the scaled_mm and mixed_precision subdirectories
-and reorganize kernels by provider (aiter, cutlass, flashinfer, etc.)
-rather than by precision type. By centralizing exports here, we
-minimize the need to update imports across other modules when the
diff -- vllm/model_executor/kernels/linear/scaled_mm/triton.py
@@ -1,283 +0,0 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py` modified +4/-4
  - runtime: `vllm/model_executor/kernels/linear/__init__.py` modified +207/-208; `vllm/model_executor/kernels/linear/scaled_mm/triton.py` removed +0/-283; `vllm/model_executor/kernels/linear/fp8/cpu.py` renamed +25/-237; `vllm/model_executor/kernels/linear/int8/cpu.py` added +219/-0; `vllm/model_executor/kernels/linear/fp8/aiter.py` renamed +25/-123; `vllm/model_executor/kernels/linear/fp8/cutlass.py` renamed +10/-133
- 验证与风险: 选中的变更文件包含测试 `tests/models/language/pooling_mteb_test/test_modernbert_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
