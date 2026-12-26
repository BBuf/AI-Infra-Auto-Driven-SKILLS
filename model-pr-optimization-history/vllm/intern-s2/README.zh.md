# vLLM Intern-S2 Preview/Mobius 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `recipes/models/internlm/Intern-S2-397B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/internlm/Intern-S2-Preview.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `vllm/model_executor/models/interns2_mobius.py` | [#50685](https://github.com/vllm-project/vllm/pull/50685), [#51149](https://github.com/vllm-project/vllm/pull/51149), [#51289](https://github.com/vllm-project/vllm/pull/51289), [#51838](https://github.com/vllm-project/vllm/pull/51838), [#52147](https://github.com/vllm-project/vllm/pull/52147), [#54079](https://github.com/vllm-project/vllm/pull/54079), [#58234](https://github.com/vllm-project/vllm/pull/58234), [#58997](https://github.com/vllm-project/vllm/pull/58997), [#66827](https://github.com/vllm-project/vllm/pull/66827), [#70784](https://github.com/vllm-project/vllm/pull/70784), [#77097](https://github.com/vllm-project/vllm/pull/77097) |
| `vllm/model_executor/models/interns2_preview.py` | [#42705](https://github.com/vllm-project/vllm/pull/42705), [#53106](https://github.com/vllm-project/vllm/pull/53106) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 15
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 16
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-05-15 | [#42705](https://github.com/vllm-project/vllm/pull/42705) | merged | [Model] Support InternS2 Preview | `vllm/model_executor/models/interns2_preview.py` |
| 2026-08-06 | [#51149](https://github.com/vllm-project/vllm/pull/51149) | merged | Interns2mobius support | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-08-11 | [#51838](https://github.com/vllm-project/vllm/pull/51838) | merged | [Refactor] Delete dead code in models | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-08-13 | [#52147](https://github.com/vllm-project/vllm/pull/52147) | merged | Standardise weight tying on `ParallelLMHead.tie_weights` | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-08-14 | [#50685](https://github.com/vllm-project/vllm/pull/50685) | merged | [Bugfix][Refactor] Keep Qwen3Next layer boundaries sequence parallel | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-08-20 | [#53106](https://github.com/vllm-project/vllm/pull/53106) | merged | Reduce `AutoWeightsLoader` kwargs | `vllm/model_executor/models/interns2_preview.py` |
| 2026-08-28 | [#54079](https://github.com/vllm-project/vllm/pull/54079) | merged | [Mypy] Fix mypy typing for model interfaces and H/I models | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-09-23 | [#58234](https://github.com/vllm-project/vllm/pull/58234) | merged | [MoE] Use GateLinear for all MoE models | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-09-29 | [#51289](https://github.com/vllm-project/vllm/pull/51289) | merged | [Model] Extend device-side mm normalization to Qwen3VL/Qwen3.5/Qwen4Next | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-10-01 | [#58997](https://github.com/vllm-project/vllm/pull/58997) | merged | [Core] Remove deprecated mamba_cache_mode "all" | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-11 | [#66827](https://github.com/vllm-project/vllm/pull/66827) | merged | [Transformers backend] Serve Qwen2-MoE with the Transformers modeling backend | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-11-12 | [#67071](https://github.com/vllm-project/vllm/pull/67071) | merged | [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases | `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml`, `vllm/entrypoints/llm.py` |
| 2026-12-01 | [#70784](https://github.com/vllm-project/vllm/pull/70784) | merged | [Bugfix][Model] Initialize video pruning state for Qwen3.5 | `vllm/model_executor/models/interns2_mobius.py` |
| 2026-12-24 | [#77097](https://github.com/vllm-project/vllm/pull/77097) | merged | [Model] Pass embed_tokens prefix to VocabParallelEmbedding across models and MTP heads | `vllm/model_executor/models/interns2_mobius.py` |

## 逐 PR diff 审计卡

### PR #42705 - [Model] Support InternS2 Preview

- 链接: https://github.com/vllm-project/vllm/pull/42705
- 状态/时间: merged / 2026-05-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_preview.py`；关联提交 `faa4b76afae3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+60/-0，可读 patch 96 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_preview.py` added +38/-0 (38 lines); hunks: -0,0 +1,38; symbols: InternS2PreviewProcessingInfo, get_hf_config, get_hf_processor, InternS2PreviewForConditionalGeneration，涉及 `InternS2PreviewProcessingInfo, get_hf_config, get_hf_processor`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_preview.py` added +38/-0 (38 lines); hunks: -0,0 +1,38; symbols: InternS2PreviewProcessingInfo, get_hf_config, get_hf_processor, InternS2PreviewForConditionalGeneration
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_preview.py
@@ -0,0 +1,38 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from collections.abc import Iterable
+import torch
+from transformers import AutoProcessor
+from vllm.multimodal import MULTIMODAL_REGISTRY
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_preview.py` added +38/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_preview.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51149 - Interns2mobius support

- 链接: https://github.com/vllm-project/vllm/pull/51149
- 状态/时间: merged / 2026-08-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `22013f74ffb0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+664/-3，可读 patch 737 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` added +562/-0 (562 lines); hunks: -0,0 +1,562; symbols: InternS2MobiusProcessingInfo, InternS2MobiusMetaMoeBlock, __init__, forward，涉及 `InternS2MobiusProcessingInfo, InternS2MobiusMetaMoeBlock, __init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` added +562/-0 (562 lines); hunks: -0,0 +1,562; symbols: InternS2MobiusProcessingInfo, InternS2MobiusMetaMoeBlock, __init__, forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -0,0 +1,562 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Intern-S2-Mobius model."""
+from collections.abc import Iterable
+from itertools import islice
+import torch
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` added +562/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51838 - [Refactor] Delete dead code in models

- 链接: https://github.com/vllm-project/vllm/pull/51838
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `fd04edef3e62`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+34/-223，可读 patch 593 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` modified +4/-11 (15 lines); hunks: -127,17 +127,10 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` modified +4/-11 (15 lines); hunks: -127,17 +127,10 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -127,17 +127,10 @@ def forward(
-        if self.experts.is_internal_router:
-            final_hidden_states = self.experts(
-                hidden_states=hidden_states,
-                router_logits=hidden_states,
-            )
-        else:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +4/-11
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52147 - Standardise weight tying on `ParallelLMHead.tie_weights`

- 链接: https://github.com/vllm-project/vllm/pull/52147
- 状态/时间: merged / 2026-08-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `80d6d557f307`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+191/-214，可读 patch 820 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` modified +7/-8 (15 lines); hunks: -443,15 +443,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` modified +7/-8 (15 lines); hunks: -443,15 +443,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -443,15 +443,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
+            self.lm_head = ParallelLMHead(
+                config.vocab_size,
+                config.hidden_size,
+                quant_config=self.quant_config,
+                prefix=maybe_prefix(prefix, "lm_head"),
+            )
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +7/-8
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50685 - [Bugfix][Refactor] Keep Qwen3Next layer boundaries sequence parallel

- 链接: https://github.com/vllm-project/vllm/pull/50685
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `c05d75aaa95c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+75/-111，可读 patch 389 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` modified +22/-35 (57 lines); hunks: -43,7 +43,7; -233,19 +233,14 @@ def forward(; symbols: forward, get_layer, embed_input_ids, use_sequence_parallel，涉及 `forward, get_layer, embed_input_ids`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` modified +22/-35 (57 lines); hunks: -43,7 +43,7; -233,19 +233,14 @@ def forward(; symbols: forward, get_layer, embed_input_ids, use_sequence_parallel
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -43,7 +43,7 @@
-from .qwen3_next import Qwen3NextAttention, _all_gather_hidden_and_residual
+from .qwen3_next import Qwen3NextAttention
@@ -233,19 +233,14 @@ def forward(
-        input_is_sequence_parallel = (
-            self.use_attn_reduce_scatter_for_moe
-            and residual is not None
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +22/-35
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53106 - Reduce `AutoWeightsLoader` kwargs

- 链接: https://github.com/vllm-project/vllm/pull/53106
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_preview.py`；关联提交 `1fe3a1571ac6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 84 个文件，+578/-569，可读 patch 2465 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_preview.py` modified +9/-5 (14 lines); hunks: -13,7 +13,7; -30,9 +30,13 @@ def get_hf_processor(self, **kwargs: object) -> AutoProcessor:; symbols: InternS2PreviewProcessingInfo, get_hf_processor, InternS2PreviewForConditionalGeneration, load_weights，涉及 `InternS2PreviewProcessingInfo, get_hf_processor, InternS2PreviewForConditionalGeneration`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_preview.py` modified +9/-5 (14 lines); hunks: -13,7 +13,7; -30,9 +30,13 @@ def get_hf_processor(self, **kwargs: object) -> AutoProcessor:; symbols: InternS2PreviewProcessingInfo, get_hf_processor, InternS2PreviewForConditionalGeneration, load_weights
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_preview.py
@@ -13,7 +13,7 @@
-from .utils import AutoWeightsLoader
+from .utils import AutoWeightsLoader, WeightsMapper
@@ -30,9 +30,13 @@ def get_hf_processor(self, **kwargs: object) -> AutoProcessor:
-    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-        loader = AutoWeightsLoader(
-            self,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_preview.py` modified +9/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_preview.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54079 - [Mypy] Fix mypy typing for model interfaces and H/I models

- 链接: https://github.com/vllm-project/vllm/pull/54079
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `21fa2c5a2a47`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+222/-137，可读 patch 983 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` modified +1/-1 (2 lines); hunks: -476,7 +476,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` modified +1/-1 (2 lines); hunks: -476,7 +476,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -476,7 +476,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
-        multimodal_config = vllm_config.model_config.multimodal_config
+        multimodal_config = vllm_config.model_config.get_multimodal_config()
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #58234 - [MoE] Use GateLinear for all MoE models

- 链接: https://github.com/vllm-project/vllm/pull/58234
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `de6674b0023b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+221/-225，可读 patch 1257 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` modified +5/-4 (9 lines); hunks: -17,7 +17,10; -93,11 +96,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` modified +5/-4 (9 lines); hunks: -17,7 +17,10; -93,11 +96,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -17,7 +17,10 @@
-from vllm.model_executor.layers.fused_moe import FusedMoEFactory
+from vllm.model_executor.layers.fused_moe import (
+    FusedMoEFactory,
+    GateLinear,
+)
@@ -93,11 +96,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +5/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51289 - [Model] Extend device-side mm normalization to Qwen3VL/Qwen3.5/Qwen4Next

- 链接: https://github.com/vllm-project/vllm/pull/51289
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `491f44adfa42`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+87/-25，可读 patch 321 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` modified +2/-0 (2 lines); hunks: -21,6 +21,7; -496,6 +497,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` modified +2/-0 (2 lines); hunks: -21,6 +21,7; -496,6 +497,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -21,6 +21,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
@@ -496,6 +497,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
+                input_norm=build_mm_input_norm(self.model_config),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #58997 - [Core] Remove deprecated mamba_cache_mode "all"

- 链接: https://github.com/vllm-project/vllm/pull/58997
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `cb6458c5ce61`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 45 个文件，+201/-1476，可读 patch 2589 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` modified +0/-6 (6 lines); hunks: -418,12 +418,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` modified +0/-6 (6 lines); hunks: -418,12 +418,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -418,12 +418,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        if vllm_config.cache_config.mamba_cache_mode == "all":
-            raise NotImplementedError(
-                "Intern-S2-Mobius does not support 'all' prefix caching; "
-                "use '--mamba-cache-mode=align' instead."
-            )
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +0/-6
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #61302 - [Doc] Host model recipes in recipes/

- 链接: https://github.com/vllm-project/vllm/pull/61302
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml`；关联提交 `b51564864122`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 193 个文件，+44859/-6，可读 patch 45089 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/internlm/Intern-S2-397B.yaml` added +253/-0 (253 lines); hunks: -0,0 +1,253；`recipes/models/internlm/Intern-S2-Preview.yaml` added +206/-0 (206 lines); hunks: -0,0 +1,206。
- 代码 diff 细节:
  - `recipes/models/internlm/Intern-S2-397B.yaml` added +253/-0 (253 lines); hunks: -0,0 +1,253
  - `recipes/models/internlm/Intern-S2-Preview.yaml` added +206/-0 (206 lines); hunks: -0,0 +1,206
- 关键代码摘录:

```diff
diff -- recipes/models/internlm/Intern-S2-397B.yaml
@@ -0,0 +1,253 @@
+meta:
+  title: "Intern-S2-397B"
+  slug: "intern-s2-397b"
+  provider: "InternLM"
+  description: "Flagship scientific multimodal MoE (397B total / 17B active) on the Qwen3.5 hybrid linear/full-attention architecture — 262K context, MTP-accelerated reasoning. BF
+  date_added: 2026-09-14
diff -- recipes/models/internlm/Intern-S2-Preview.yaml
@@ -0,0 +1,206 @@
+meta:
+  title: "Intern-S2-Preview"
+  slug: "intern-s2-preview"
+  provider: "InternLM"
+  description: "Scientific multimodal MoE (36B total / 3B active) continued pre-trained from Qwen3.5 — hybrid linear/full attention, 262K context, MTP-accelerated reasoning. BF16
+  date_added: 2026-05-15
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/internlm/Intern-S2-397B.yaml` added +253/-0; `recipes/models/internlm/Intern-S2-Preview.yaml` added +206/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml`, `vllm/model_executor/models/interns2_mobius.py`, `vllm/model_executor/models/interns2_preview.py`；关联提交 `1bd28e713bb9`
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

### PR #66827 - [Transformers backend] Serve Qwen2-MoE with the Transformers modeling backend

- 链接: https://github.com/vllm-project/vllm/pull/66827
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `8d5b613174f3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+20/-511，可读 patch 691 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` modified +2/-2 (4 lines); hunks: -31,6 +31,7; -40,7 +41,6; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` modified +2/-2 (4 lines); hunks: -31,6 +31,7; -40,7 +41,6; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -31,6 +31,7 @@
+from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
@@ -40,7 +41,6 @@
-from .qwen2_moe import Qwen2MoeMLP
@@ -156,7 +156,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        self.shared_expert = Qwen2MoeMLP(
+        self.shared_expert = Qwen3MoeMLP(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #67071 - [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases

- 链接: https://github.com/vllm-project/vllm/pull/67071
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml`；关联提交 `3b95523ed904`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 153 个文件，+199/-462，可读 patch 2952 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/internlm/Intern-S2-397B.yaml` modified +1/-1 (2 lines); hunks: -234,7 +234,7 @@ guide: |；`recipes/models/internlm/Intern-S2-Preview.yaml` modified +1/-1 (2 lines); hunks: -196,7 +196,7 @@ guide: |；`vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM，涉及 `LLM`；`vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization，涉及 `CacheConfig, device_memory_utilization`。
- 代码 diff 细节:
  - `recipes/models/internlm/Intern-S2-397B.yaml` modified +1/-1 (2 lines); hunks: -234,7 +234,7 @@ guide: |
  - `recipes/models/internlm/Intern-S2-Preview.yaml` modified +1/-1 (2 lines); hunks: -196,7 +196,7 @@ guide: |
  - `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM
  - `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization
  - `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len
- 关键代码摘录:

```diff
diff -- recipes/models/internlm/Intern-S2-397B.yaml
@@ -234,7 +234,7 @@ guide: |
-    or lower `--gpu-memory-utilization` headroom.
+    or lower `--max-num-seqs`.
diff -- recipes/models/internlm/Intern-S2-Preview.yaml
@@ -196,7 +196,7 @@ guide: |
-    or lower `--gpu-memory-utilization` headroom.
+    or lower `--max-num-seqs`.
diff -- vllm/entrypoints/llm.py
@@ -110,6 +110,10 @@ class LLM(
+            With the extensible KV cache (the default on CUDA and ROCm), leave
+            it unset unless the GPU is shared with other processes or
+            something else needs memory that vLLM does not measure; see the
+            "GPU Memory Utilization" section of the optimization guide.
diff -- vllm/config/cache.py
@@ -224,7 +224,14 @@ class CacheConfig:
-    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`."""
+    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`.
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/internlm/Intern-S2-397B.yaml` modified +1/-1; `recipes/models/internlm/Intern-S2-Preview.yaml` modified +1/-1
  - runtime: `vllm/entrypoints/llm.py` modified +4/-0; `vllm/config/cache.py` modified +8/-1; `vllm/v1/core/kv_cache_planning.py` modified +7/-2; `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/entrypoints/llm.py`, `vllm/config/cache.py`, `vllm/v1/core/kv_cache_planning.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #70784 - [Bugfix][Model] Initialize video pruning state for Qwen3.5

- 链接: https://github.com/vllm-project/vllm/pull/70784
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `cd7499201457`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+9/-36，可读 patch 108 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/interns2_mobius.py` modified +1/-4 (5 lines); hunks: -478,10 +478,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/model_executor/models/interns2_mobius.py` modified +1/-4 (5 lines); hunks: -478,10 +478,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -478,10 +478,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
-        self.is_multimodal_pruning_enabled = (
-            multimodal_config.is_multimodal_pruning_enabled()
-        )
-        self.video_pruning_rate = multimodal_config.video_pruning_rate
+        self._init_video_pruning(multimodal_config)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/interns2_mobius.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #77097 - [Model] Pass embed_tokens prefix to VocabParallelEmbedding across models and MTP heads

- 链接: https://github.com/vllm-project/vllm/pull/77097
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/model_executor/models/interns2_mobius.py`；关联提交 `bec78a7df777`
- 自动提取（不是人工审计）: GitHub files API，22 个文件，+26/-2，可读补丁 182 行。

- `vllm/model_executor/models/interns2_mobius.py` modified +1/-0 (1 lines); hunks: -303,6 +303,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -303,6 +303,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
+            prefix=maybe_prefix(prefix, "embed_tokens"),
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
