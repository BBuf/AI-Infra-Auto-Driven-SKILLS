# SGLang IQuest Q1/LoopCoder 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#41818](https://github.com/sgl-project/sglang/pull/41818) |
| `python/sglang/srt/configs/iquest_q1.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590) |
| `python/sglang/srt/function_call/iquest_q1_detector.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#57401](https://github.com/sgl-project/sglang/pull/57401), [#58043](https://github.com/sgl-project/sglang/pull/58043) |
| `python/sglang/srt/models/iquest_loopcoder.py` | [#16348](https://github.com/sgl-project/sglang/pull/16348), [#17784](https://github.com/sgl-project/sglang/pull/17784), [#21135](https://github.com/sgl-project/sglang/pull/21135), [#28567](https://github.com/sgl-project/sglang/pull/28567), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#48758](https://github.com/sgl-project/sglang/pull/48758), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/models/iquest_q1.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#41815](https://github.com/sgl-project/sglang/pull/41815), [#42311](https://github.com/sgl-project/sglang/pull/42311), [#42312](https://github.com/sgl-project/sglang/pull/42312), [#42348](https://github.com/sgl-project/sglang/pull/42348), [#42426](https://github.com/sgl-project/sglang/pull/42426), [#42481](https://github.com/sgl-project/sglang/pull/42481), [#44993](https://github.com/sgl-project/sglang/pull/44993), [#48781](https://github.com/sgl-project/sglang/pull/48781) |
| `python/sglang/srt/models/iquest_q1_mtp.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#48781](https://github.com/sgl-project/sglang/pull/48781) |
| `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#48053](https://github.com/sgl-project/sglang/pull/48053), [#51524](https://github.com/sgl-project/sglang/pull/51524) |
| `test/registered/unit/function_call/test_iquest_q1_detector.py` | [#41590](https://github.com/sgl-project/sglang/pull/41590), [#46481](https://github.com/sgl-project/sglang/pull/46481), [#53957](https://github.com/sgl-project/sglang/pull/53957) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 27
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 27
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-01-12 | [#16348](https://github.com/sgl-project/sglang/pull/16348) | merged | [Model] Support IQuest-Coder-40B-Loop | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-03-18 | [#17784](https://github.com/sgl-project/sglang/pull/17784) | merged | Upgrade transformers==5.3.0 | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-03-26 | [#21135](https://github.com/sgl-project/sglang/pull/21135) | merged | fix: use get_rope_config() to support models without rope_parameters | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-09-03 | [#37210](https://github.com/sgl-project/sglang/pull/37210) | merged | [CI][RFC] Replace black-jupyter with ruff-format | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-09-29 | [#41590](https://github.com/sgl-project/sglang/pull/41590) | merged | [Model] Add IQuest Q1 support and MTP draft | `python/sglang/srt/models/iquest_q1.py`, `test/registered/unit/function_call/test_iquest_q1_detector.py`, `test/registered/unit/models/test_iquest_q1.py` |
| 2026-09-30 | [#41815](https://github.com/sgl-project/sglang/pull/41815) | merged | [Refactor] Stop passing models' layers the placement they already read | `python/sglang/srt/models/iquest_q1.py` |
| 2026-09-30 | [#41818](https://github.com/sgl-project/sglang/pull/41818) | merged | [Feature] Add --attn-dp-size and deprecate --enable-dp-attention | `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` |
| 2026-10-03 | [#42311](https://github.com/sgl-project/sglang/pull/42311) | merged | [Refactor] Build the ZAYA1, IQuest-Q1 and Gemma 4 decoders from stage boundaries | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-03 | [#42312](https://github.com/sgl-project/sglang/pull/42312) | merged | [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-03 | [#42348](https://github.com/sgl-project/sglang/pull/42348) | merged | [Refactor] Let the remaining placement consumers read the parallel context | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-04 | [#42481](https://github.com/sgl-project/sglang/pull/42481) | merged | [Refactor] Build layer stacks in order with append_stages | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-07 | [#42426](https://github.com/sgl-project/sglang/pull/42426) | merged | [Refactor] Let linear layers select their parallel group | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-20 | [#44993](https://github.com/sgl-project/sglang/pull/44993) | merged | [Refactor] moe: Derive layer contracts from the selected quant method | `python/sglang/srt/models/iquest_q1.py` |
| 2026-10-26 | [#46481](https://github.com/sgl-project/sglang/pull/46481) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_iquest_q1_detector.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-11-05 | [#48053](https://github.com/sgl-project/sglang/pull/48053) | merged | [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small | `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` |
| 2026-11-06 | [#48758](https://github.com/sgl-project/sglang/pull/48758) | merged | [Refactor] utils: Move domain-dependent modules out of `srt.utils` | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/iquest_loopcoder.py`, `python/sglang/srt/models/iquest_q1.py`, `python/sglang/srt/models/iquest_q1_mtp.py` |
| 2026-11-27 | [#51524](https://github.com/sgl-project/sglang/pull/51524) | merged | [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does | `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_iquest_q1_detector.py` |
| 2026-12-13 | [#57401](https://github.com/sgl-project/sglang/pull/57401) | merged | [Fix] deps: Replace orjson with meteorjson to avoid its unpatched RCE | `python/sglang/srt/function_call/iquest_q1_detector.py` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx`, `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`, `python/sglang/srt/mem_cache/storage/flexkv/README.md` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/models/iquest_loopcoder.py` |
| 2026-12-22 | [#58043](https://github.com/sgl-project/sglang/pull/58043) | merged | [Fix] openai: Preserve integers beyond 64 bits across JSON request and tool-argument parsing | `python/sglang/srt/function_call/iquest_q1_detector.py` |

## 逐 PR diff 审计卡

### PR #16348 - [Model] Support IQuest-Coder-40B-Loop

- 链接: https://github.com/sgl-project/sglang/pull/16348
- 状态/时间: merged / 2026-01-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_loopcoder.py`；关联提交 `7b682de870d4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+524/-1，可读 patch 551 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_loopcoder.py` added +498/-0 (498 lines); hunks: -0,0 +1,498; symbols: LoopGateProjection, __init__, forward, LoopCoderAttention，涉及 `LoopGateProjection, __init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_loopcoder.py` added +498/-0 (498 lines); hunks: -0,0 +1,498; symbols: LoopGateProjection, __init__, forward, LoopCoderAttention
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -0,0 +1,498 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` added +498/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17784 - Upgrade transformers==5.3.0

- 链接: https://github.com/sgl-project/sglang/pull/17784
- 状态/时间: merged / 2026-03-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_loopcoder.py`；关联提交 `d1e95af28206`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+1136/-343，可读 patch 2752 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -166,8 +166,8 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -166,8 +166,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -166,8 +166,8 @@ def __init__(
-        rope_theta = getattr(config, "rope_theta", 10000)
-        rope_scaling = getattr(config, "rope_scaling", None)
+        rope_theta = config.rope_parameters["rope_theta"]
+        rope_scaling = config.rope_parameters
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21135 - fix: use get_rope_config() to support models without rope_parameters

- 链接: https://github.com/sgl-project/sglang/pull/21135
- 状态/时间: merged / 2026-03-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_loopcoder.py`；关联提交 `646573e4e8d1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+44/-42，可读 patch 342 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -39,6 +39,7; -166,8 +167,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -39,6 +39,7; -166,8 +167,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -39,6 +39,7 @@
+from sglang.srt.utils.hf_transformers_utils import get_rope_config
@@ -166,8 +167,7 @@ def __init__(
-        rope_theta = config.rope_parameters["rope_theta"]
-        rope_scaling = config.rope_parameters
+        rope_theta, rope_scaling = get_rope_config(config)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- 链接: https://github.com/sgl-project/sglang/pull/28567
- 状态/时间: merged / 2026-06-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_loopcoder.py`；关联提交 `53318911cab4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 184 个文件，+1865/-1727，可读 patch 8932 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -20,7 +20,6; -38,6 +37,7; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -20,7 +20,6; -38,6 +37,7; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -20,7 +20,6 @@
-from sglang.srt.distributed import get_tensor_model_parallel_world_size
@@ -38,6 +37,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -64,7 +64,7 @@ def __init__(
-        tp_size = get_tensor_model_parallel_world_size()
+        tp_size = get_parallel().tp_size
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- 链接: https://github.com/sgl-project/sglang/pull/37210
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_loopcoder.py`；关联提交 `28262c20df6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1411 个文件，+7767/-8177，可读 patch 38144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -90,9 +90,9 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -90,9 +90,9 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -90,9 +90,9 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:
-        assert (
-            num_heads == self.num_heads
-        ), f"Expected {self.num_heads} heads, got {num_heads}"
+        assert num_heads == self.num_heads, (
+            f"Expected {self.num_heads} heads, got {num_heads}"
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41590 - [Model] Add IQuest Q1 support and MTP draft

- 链接: https://github.com/sgl-project/sglang/pull/41590
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`, `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx`, `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py`, `python/sglang/srt/configs/iquest_q1.py`, `python/sglang/srt/function_call/iquest_q1_detector.py` 等 9 个文件；关联提交 `79cafec013d0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+2778/-29，可读 patch 3214 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_q1.py` added +732/-0 (732 lines); hunks: -0,0 +1,732; symbols: _apply_learned_sink_kernel, _apply_learned_sink, IQuestQ1RMSNorm, __init__，涉及 `_apply_learned_sink_kernel, _apply_learned_sink, IQuestQ1RMSNorm`；`test/registered/unit/function_call/test_iquest_q1_detector.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: TestIQuestQ1Detector, setUp, test_surrounding_text_is_preserved_in_each_mode, test_non_stream_preserves_unparsed_text_around_valid_calls，涉及 `TestIQuestQ1Detector, setUp, test_surrounding_text_is_preserved_in_each_mode`；`test/registered/unit/models/test_iquest_q1.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: TestIQuestQ1WeightLoading, test_target_ignores_native_mtp_weights, test_unrecognized_quantized_parameters_warn_but_partial_weights_fail, test_target_fused_loaders_require_every_checkpoint_shard，涉及 `TestIQuestQ1WeightLoading, test_target_ignores_native_mtp_weights, test_unrecognized_quantized_parameters_warn_but_partial_weights_fail`；`python/sglang/srt/configs/iquest_q1.py` added +217/-0 (217 lines); hunks: -0,0 +1,217; symbols: IQuestQ1Config, __init__, IQuestQ1MTPConfig，涉及 `IQuestQ1Config, __init__, IQuestQ1MTPConfig`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_q1.py` added +732/-0 (732 lines); hunks: -0,0 +1,732; symbols: _apply_learned_sink_kernel, _apply_learned_sink, IQuestQ1RMSNorm, __init__
  - `test/registered/unit/function_call/test_iquest_q1_detector.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: TestIQuestQ1Detector, setUp, test_surrounding_text_is_preserved_in_each_mode, test_non_stream_preserves_unparsed_text_around_valid_calls
  - `test/registered/unit/models/test_iquest_q1.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: TestIQuestQ1WeightLoading, test_target_ignores_native_mtp_weights, test_unrecognized_quantized_parameters_warn_but_partial_weights_fail, test_target_fused_loaders_require_every_checkpoint_shard
  - `python/sglang/srt/configs/iquest_q1.py` added +217/-0 (217 lines); hunks: -0,0 +1,217; symbols: IQuestQ1Config, __init__, IQuestQ1MTPConfig
  - `python/sglang/srt/models/iquest_q1_mtp.py` added +204/-0 (204 lines); hunks: -0,0 +1,204; symbols: IQuestQ1MTPInnerLayer, __init__, forward, IQuestQ1MTPLayer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -0,0 +1,732 @@
+import logging
+from typing import Iterable, Optional, Tuple
+import torch
+import triton
+import triton.language as tl
+from torch import nn
diff -- test/registered/unit/function_call/test_iquest_q1_detector.py
@@ -0,0 +1,245 @@
+import json
+import unittest
+from types import SimpleNamespace
+from sglang.srt.entrypoints.openai.protocol import (
+    Function,
+    Tool,
diff -- test/registered/unit/models/test_iquest_q1.py
@@ -0,0 +1,223 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_q1.py` added +732/-0; `python/sglang/srt/configs/iquest_q1.py` added +217/-0; `python/sglang/srt/models/iquest_q1_mtp.py` added +204/-0; `python/sglang/srt/function_call/iquest_q1_detector.py` added +176/-0
  - tests: `test/registered/unit/function_call/test_iquest_q1_detector.py` added +245/-0; `test/registered/unit/models/test_iquest_q1.py` added +223/-0; `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` added +104/-0
  - docs: `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx` added +80/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_iquest_q1_detector.py`, `test/registered/unit/models/test_iquest_q1.py`, `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41815 - [Refactor] Stop passing models' layers the placement they already read

- 链接: https://github.com/sgl-project/sglang/pull/41815
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_q1.py`；关联提交 `00659ac0998b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+11/-32，可读 patch 148 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_q1.py` modified +0/-2 (2 lines); hunks: -294,8 +294,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_q1.py` modified +0/-2 (2 lines); hunks: -294,8 +294,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -294,8 +294,6 @@ def __init__(
-            kv_tp_rank=attn_tp_rank,
-            kv_tp_size=attn_tp_size,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_q1.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41818 - [Feature] Add --attn-dp-size and deprecate --enable-dp-attention

- 链接: https://github.com/sgl-project/sglang/pull/41818
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py`；关联提交 `a9c97c9f6973`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 366 个文件，+1697/-1900，可读 patch 11488 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` modified +2/-1 (3 lines); hunks: -5,6 +5,7; -33,7 +34,7 @@ def _iquest_q1_overrides(server_args: Any, hf_config: Any) ->...; symbols: _iquest_q1_overrides，涉及 `_iquest_q1_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` modified +2/-1 (3 lines); hunks: -5,6 +5,7; -33,7 +34,7 @@ def _iquest_q1_overrides(server_args: Any, hf_config: Any) ->...; symbols: _iquest_q1_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/iquest_q1.py
@@ -5,6 +5,7 @@
+from sglang.srt.runtime_context import attn_dp_enabled_of
@@ -33,7 +34,7 @@ def _iquest_q1_overrides(server_args: Any, hf_config: Any) -> dict:
-    if cfg.enable_dp_attention:
+    if attn_dp_enabled_of(cfg):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/iquest_q1.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42311 - [Refactor] Build the ZAYA1, IQuest-Q1 and Gemma 4 decoders from stage boundaries

- 链接: https://github.com/sgl-project/sglang/pull/42311
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_q1.py`；关联提交 `71b04e02cfd8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+433/-174，可读 patch 1082 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_q1.py` modified +89/-20 (109 lines); hunks: -9,6 +9,17; -180,8 +191,10 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_q1.py` modified +89/-20 (109 lines); hunks: -9,6 +9,17; -180,8 +191,10 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -9,6 +9,17 @@
+from sglang.srt.layers.layer_boundary import (
+    declare_attn,
+    declare_ffn,
+    make_stages,
+)
+from sglang.srt.layers.layer_boundary.output import OutputTransform
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +89/-20
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_q1.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42312 - [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use

- 链接: https://github.com/sgl-project/sglang/pull/42312
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_q1.py`；关联提交 `7be5e3473cdb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 73 个文件，+290/-429，可读 patch 1678 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_q1.py` modified +2/-3 (5 lines); hunks: -532,9 +532,8 @@ def forward(; symbols: forward, IQuestQ1Model，涉及 `forward, IQuestQ1Model`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_q1.py` modified +2/-3 (5 lines); hunks: -532,9 +532,8 @@ def forward(; symbols: forward, IQuestQ1Model
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -532,9 +532,8 @@ def forward(
-        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
-            mlp_output = self.mlp(hidden_states)
-        return ffn_exit.finish(mlp_output)
+        mlp_output = self.mlp(hidden_states)
+        return self.ffn_boundary.finish(mlp_output, forward_batch)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_q1.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42348 - [Refactor] Let the remaining placement consumers read the parallel context

- 链接: https://github.com/sgl-project/sglang/pull/42348
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_q1.py`；关联提交 `10edb05e72af`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 73 个文件，+875/-362，可读 patch 2678 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_q1.py` modified +9/-0 (9 lines); hunks: -9,6 +9,7; -313,6 +314,14 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_q1.py` modified +9/-0 (9 lines); hunks: -9,6 +9,7; -313,6 +314,14 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -9,6 +9,7 @@
+from sglang.srt.layers.dp_attention import reject_attn_tp_shard_with_tp_reduce
@@ -313,6 +314,14 @@ def __init__(
+        # The decoder boundary reduces partial attention outputs. Only a
+        # standalone attention that owns its TP reduction needs this guard.
+        if reduce_results:
+            reject_attn_tp_shard_with_tp_reduce(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +9/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_q1.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42481 - [Refactor] Build layer stacks in order with append_stages

- 链接: https://github.com/sgl-project/sglang/pull/42481
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_q1.py`；关联提交 `1f299e9f2f34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 96 个文件，+1848/-1293，可读 patch 5539 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_q1.py` modified +2/-8 (10 lines); hunks: -11,9 +11,9; -496,7 +496,7 @@ def __init__(; symbols: __init__, _attn_output，涉及 `__init__, _attn_output`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_q1.py` modified +2/-8 (10 lines); hunks: -11,9 +11,9; -496,7 +496,7 @@ def __init__(; symbols: __init__, _attn_output
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -11,9 +11,9 @@
+    append_stages,
-    make_stages,
@@ -496,7 +496,7 @@ def __init__(
-        self.attn_boundary, self.ffn_boundary = make_stages(
+        self.attn_boundary, self.ffn_boundary = append_stages(
@@ -515,12 +515,6 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +2/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_q1.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42426 - [Refactor] Let linear layers select their parallel group

- 链接: https://github.com/sgl-project/sglang/pull/42426
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_q1.py`；关联提交 `4c5130ac5ab9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+832/-177，可读 patch 1816 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_q1.py` modified +2/-4 (6 lines); hunks: -310,8 +310,7 @@ def __init__(; -327,8 +326,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_q1.py` modified +2/-4 (6 lines); hunks: -310,8 +310,7 @@ def __init__(; -327,8 +326,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -310,8 +310,7 @@ def __init__(
-            tp_rank=attn_tp_rank,
-            tp_size=attn_tp_size,
+            parallel_group="attn_tp",
@@ -327,8 +326,7 @@ def __init__(
-            tp_rank=attn_tp_rank,
-            tp_size=attn_tp_size,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_q1.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- 链接: https://github.com/sgl-project/sglang/pull/44993
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_q1.py`；关联提交 `4f8f06faf3ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+2599/-372，可读 patch 4583 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_q1.py` modified +4/-0 (4 lines); hunks: -222,6 +222,10 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_q1.py` modified +4/-0 (4 lines); hunks: -222,6 +222,10 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_q1.py
@@ -222,6 +222,10 @@ def __init__(
+        self.topk.bind_runner_backend(
+            self.experts.runner_backend,
+            routing_method_type=self.experts.routing_method_type,
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_q1.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_q1.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46481 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/46481
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_iquest_q1_detector.py`；关联提交 `fb40bdcff3b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1142 个文件，+1170/-1170，可读 patch 10330 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestIQuestQ1Detector，涉及 `TestIQuestQ1Detector`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestIQuestQ1Detector
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_iquest_q1_detector.py
@@ -13,7 +13,7 @@
-register_cpu_ci(est_time=2, suite="base-a-test-cpu")
+register_cpu_ci(est_time=11, suite="base-a-test-cpu")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_iquest_q1_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- 链接: https://github.com/sgl-project/sglang/pull/47990
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_loopcoder.py`；关联提交 `5bffd7427425`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 648 个文件，+1559/-3192，可读 patch 13111 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -39,7 +39,7 @@
-from sglang.srt.utils.hf_transformers_utils import get_rope_config
+from sglang.srt.utils.hf_transformers import get_rope_config
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48053 - [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small

- 链接: https://github.com/sgl-project/sglang/pull/48053
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`；关联提交 `29e9bbfa856f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 368 个文件，+387/-379，可读 patch 3363 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7; symbols: torch_reference，涉及 `torch_reference`。
- 代码 diff 细节:
  - `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7; symbols: torch_reference
- 关键代码摘录:

```diff
diff -- test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py
@@ -6,7 +6,7 @@
-register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48758 - [Refactor] utils: Move domain-dependent modules out of `srt.utils`

- 链接: https://github.com/sgl-project/sglang/pull/48758
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_loopcoder.py`；关联提交 `93cfea6b12a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 185 个文件，+355/-380，可读 patch 2976 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -20,6 +20,7; -39,7 +40,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -20,6 +20,7; -39,7 +40,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -20,6 +20,7 @@
+from sglang.srt.hf_transformers import get_rope_config
@@ -39,7 +40,6 @@
-from sglang.srt.utils.hf_transformers import get_rope_config
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_loopcoder.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_loopcoder.py`, `python/sglang/srt/models/iquest_q1.py`, `python/sglang/srt/models/iquest_q1_mtp.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-1 (3 lines); hunks: -31,6 +31,8; -39,7 +41,6；`python/sglang/srt/models/iquest_q1.py` modified +2/-1 (3 lines); hunks: -36,14 +36,15；`python/sglang/srt/models/iquest_q1_mtp.py` modified +1/-1 (2 lines); hunks: -6,6 +6,7; -17,7 +18,6; symbols: IQuestQ1MTPInnerLayer，涉及 `IQuestQ1MTPInnerLayer`。
- 代码 diff 细节:
  - `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-1 (3 lines); hunks: -31,6 +31,8; -39,7 +41,6
  - `python/sglang/srt/models/iquest_q1.py` modified +2/-1 (3 lines); hunks: -36,14 +36,15
  - `python/sglang/srt/models/iquest_q1_mtp.py` modified +1/-1 (2 lines); hunks: -6,6 +6,7; -17,7 +18,6; symbols: IQuestQ1MTPInnerLayer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -31,6 +31,8 @@
+from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.layer_list import make_layers
@@ -39,7 +41,6 @@
-from sglang.srt.utils import add_prefix, make_layers
diff -- python/sglang/srt/models/iquest_q1.py
@@ -36,14 +36,15 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
+from sglang.srt.layers.utils.layer_list import make_layers
-from sglang.srt.utils import add_prefix, make_layers, set_weight_attrs
diff -- python/sglang/srt/models/iquest_q1_mtp.py
@@ -6,6 +6,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -17,7 +18,6 @@
-from sglang.srt.utils import add_prefix
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-1; `python/sglang/srt/models/iquest_q1.py` modified +2/-1; `python/sglang/srt/models/iquest_q1_mtp.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/iquest_loopcoder.py`, `python/sglang/srt/models/iquest_q1.py`, `python/sglang/srt/models/iquest_q1_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51524 - [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does

- 链接: https://github.com/sgl-project/sglang/pull/51524
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`；关联提交 `db8c562023fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 126 个文件，+268/-128，可读 patch 1615 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +2/-1 (3 lines); hunks: -3,10 +3,11; symbols: torch_reference，涉及 `torch_reference`。
- 代码 diff 细节:
  - `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +2/-1 (3 lines); hunks: -3,10 +3,11; symbols: torch_reference
- 关键代码摘录:

```diff
diff -- test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py
@@ -3,10 +3,11 @@
-from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
+register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_iquest_q1_learned_sink.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53957 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/53957
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_iquest_q1_detector.py`；关联提交 `22a8bda2c80b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1259 个文件，+1284/-1284，可读 patch 11371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestIQuestQ1Detector，涉及 `TestIQuestQ1Detector`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestIQuestQ1Detector
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_iquest_q1_detector.py
@@ -13,7 +13,7 @@
-register_cpu_ci(est_time=11, suite="base-a-test-cpu")
+register_cpu_ci(est_time=2, suite="base-a-test-cpu")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_iquest_q1_detector.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_iquest_q1_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57401 - [Fix] deps: Replace orjson with meteorjson to avoid its unpatched RCE

- 链接: https://github.com/sgl-project/sglang/pull/57401
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/iquest_q1_detector.py`；关联提交 `40bb7c23fda8`
- 自动提取（不是人工审计）: GitHub files API，53 个文件，+268/-136，可读补丁 1382 行。

- `python/sglang/srt/function_call/iquest_q1_detector.py` modified +2/-2 (4 lines); hunks: -1,4 +1,4; -143,7 +143,7 @@ def has_tool_call(self, text):; symbols: has_tool_call, detect_and_parse

```diff
diff -- python/sglang/srt/function_call/iquest_q1_detector.py
@@ -1,4 +1,4 @@
-import orjson
+import meteorjson
@@ -143,7 +143,7 @@ def has_tool_call(self, text):
-        value = orjson.loads(text)
+        value = meteorjson.loads(text)
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: IQuest-Q1

```diff
diff -- docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx
@@ -3,8 +3,11 @@ title: IQuest-Q1
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- 链接: https://github.com/sgl-project/sglang/pull/58324
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx`, `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx`；关联提交 `7ee124b5277c`
- 自动提取（不是人工审计）: GitHub files API，57 个文件，+158/-136，可读补丁 846 行。

- `docs/src/snippets/configs/IQuestLab/iquest-q1.jsx` modified +1/-1 (2 lines); hunks: -31,7 +31,7 @@ export const config = {
- `docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx` modified +1/-1 (2 lines); hunks: -17,7 +17,7 @@ capabilities: [moe, reasoning, tool-calling]
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/src/snippets/configs/IQuestLab/iquest-q1.jsx
@@ -31,7 +31,7 @@ export const config = {
-  dockerImages: { h200: "lmsysorg/sglang:dev" },
+  dockerImages: { h200: "lmsysorg/sglang-nightly:dev" },
diff -- docs/cookbook/autoregressive/IQuestLab/IQuest-Q1.mdx
@@ -17,7 +17,7 @@ capabilities: [moe, reasoning, tool-calling]
-docker pull lmsysorg/sglang:dev
+docker pull lmsysorg/sglang-nightly:dev
diff -- python/sglang/srt/mem_cache/storage/flexkv/README.md
@@ -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.
-* `lmsysorg/sglang:dev` (or any sglang container with CUDA 12.x + torch 2.10+).
+* `lmsysorg/sglang-nightly:dev` (or any sglang container with CUDA 12.x + torch 2.10+).
@@ -32,7 +32,7 @@ docker run -d --name flexkv-sglang \
-  lmsysorg/sglang:dev sleep infinity
+  lmsysorg/sglang-nightly:dev sleep infinity
@@ -104,7 +104,7 @@ docker exec -d flexkv-sglang bash -c '
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- 链接: https://github.com/sgl-project/sglang/pull/59086
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/iquest_loopcoder.py`；关联提交 `38aa6c343b0e`
- 自动提取（不是人工审计）: GitHub files API，331 个文件，+7634/-15000，可读补丁 36306 行。

- `python/sglang/srt/models/iquest_loopcoder.py` modified +2/-10 (12 lines); hunks: -29,7 +29,7; -133,15 +133,7 @@ def __init__(; symbols: __init__

```diff
diff -- python/sglang/srt/models/iquest_loopcoder.py
@@ -29,7 +29,7 @@
-from sglang.srt.layers.radix_attention import RadixAttention
+from sglang.srt.layers.radix_attention import RadixAttention, init_tp_attention_heads
@@ -133,15 +133,7 @@ def __init__(
-        self.total_num_heads = num_heads
-        assert self.total_num_heads % tp_size == 0
-        self.num_heads = self.total_num_heads // tp_size
```

### PR #58043 - [Fix] openai: Preserve integers beyond 64 bits across JSON request and tool-argument parsing

- 链接: https://github.com/sgl-project/sglang/pull/58043
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/iquest_q1_detector.py`；关联提交 `1433bf945d2c`
- 自动提取（不是人工审计）: GitHub files API，19 个文件，+201/-86，可读补丁 761 行。

- `python/sglang/srt/function_call/iquest_q1_detector.py` modified +2/-3 (5 lines); hunks: -1,5 +1,3; -8,6 +6,7; symbols: IQuestQ1Detector, has_tool_call, detect_and_parse

```diff
diff -- python/sglang/srt/function_call/iquest_q1_detector.py
@@ -1,5 +1,3 @@
-import meteorjson
@@ -8,6 +6,7 @@
+from sglang.srt.utils.json_response import loads_json
@@ -143,7 +142,7 @@ def has_tool_call(self, text):
-        value = meteorjson.loads(text)
+        value = loads_json(text)
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
