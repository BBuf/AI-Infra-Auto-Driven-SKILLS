# SGLang GigaChat 3.5/4 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cards/providers/gigachat-dark.svg` | [#61350](https://github.com/sgl-project/sglang/pull/61350) |
| `docs/cards/providers/gigachat-light.svg` | [#61350](https://github.com/sgl-project/sglang/pull/61350) |
| `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#50613](https://github.com/sgl-project/sglang/pull/50613), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#50613](https://github.com/sgl-project/sglang/pull/50613), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` | [#50613](https://github.com/sgl-project/sglang/pull/50613), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#57391](https://github.com/sgl-project/sglang/pull/57391) |
| `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#57391](https://github.com/sgl-project/sglang/pull/57391) |
| `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/ai-sage/gigachat4-benchmarks.jsx` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `docs/src/snippets/configs/ai-sage/gigachat4.jsx` | [#50613](https://github.com/sgl-project/sglang/pull/50613), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/ai-sage--GigaChat4-708B-A41B.json` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189), [#40971](https://github.com/sgl-project/sglang/pull/40971) |
| `python/sglang/srt/arg_groups/model_overrides/gigachat4.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/configs/gigachat35.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189), [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/configs/gigachat4.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/function_call/gigachat35_detector.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189) |
| `python/sglang/srt/function_call/gigachat3_detector.py` | [#14765](https://github.com/sgl-project/sglang/pull/14765), [#19886](https://github.com/sgl-project/sglang/pull/19886) |
| `python/sglang/srt/function_call/gigachat4_detector.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/models/gigachat35.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189), [#40342](https://github.com/sgl-project/sglang/pull/40342), [#41252](https://github.com/sgl-project/sglang/pull/41252), [#41254](https://github.com/sgl-project/sglang/pull/41254), [#41438](https://github.com/sgl-project/sglang/pull/41438), [#41548](https://github.com/sgl-project/sglang/pull/41548), [#41549](https://github.com/sgl-project/sglang/pull/41549), [#41551](https://github.com/sgl-project/sglang/pull/41551), [#41553](https://github.com/sgl-project/sglang/pull/41553), [#41554](https://github.com/sgl-project/sglang/pull/41554), [#41555](https://github.com/sgl-project/sglang/pull/41555), [#41557](https://github.com/sgl-project/sglang/pull/41557), ... (24 total) |
| `python/sglang/srt/models/gigachat35_mtp.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189), [#40342](https://github.com/sgl-project/sglang/pull/40342), [#41548](https://github.com/sgl-project/sglang/pull/41548), [#41549](https://github.com/sgl-project/sglang/pull/41549), [#41553](https://github.com/sgl-project/sglang/pull/41553), [#41554](https://github.com/sgl-project/sglang/pull/41554), [#41555](https://github.com/sgl-project/sglang/pull/41555), [#41750](https://github.com/sgl-project/sglang/pull/41750), [#41812](https://github.com/sgl-project/sglang/pull/41812), [#42481](https://github.com/sgl-project/sglang/pull/42481), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#48781](https://github.com/sgl-project/sglang/pull/48781), ... (13 total) |
| `python/sglang/srt/models/gigachat4.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/models/gigachat4_dflash2.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/models/gigachat4_mtp.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `test/registered/unit/function_call/test_gigachat4_detector.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 37
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 37
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-02-03 | [#14765](https://github.com/sgl-project/sglang/pull/14765) | merged | Gigachat 3 tool parser and tests | `python/sglang/srt/function_call/gigachat3_detector.py` |
| 2026-03-18 | [#19886](https://github.com/sgl-project/sglang/pull/19886) | merged | Add gigachat3.1 parser | `python/sglang/srt/function_call/gigachat3_detector.py` |
| 2026-09-21 | [#29189](https://github.com/sgl-project/sglang/pull/29189) | merged | [Feature] Gigachat 3.5 support | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/configs/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-21 | [#40342](https://github.com/sgl-project/sglang/pull/40342) | merged | Deprecate the parallel getters the context answers, and ratchet them shut | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-23 | [#40971](https://github.com/sgl-project/sglang/pull/40971) | merged | [Refactor] Trim server configuration and runtime context comments | `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` |
| 2026-09-26 | [#41252](https://github.com/sgl-project/sglang/pull/41252) | merged | [Refactor] Choose prepare_attn / prepare_mlp steps and fused kernels at construction | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-26 | [#41254](https://github.com/sgl-project/sglang/pull/41254) | merged | [Refactor] Declare at construction the layers whose FFN completes its own reduction | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-27 | [#41438](https://github.com/sgl-project/sglang/pull/41438) | merged | [Refactor] Choose every layer's boundaries from declarations and remove the scatter-mode selection | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-29 | [#41118](https://github.com/sgl-project/sglang/pull/41118) | merged | [Docs] Add GigaChat 3.5 and GigaChat 3.5 Reasoning cookbook pages | `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` |
| 2026-09-29 | [#41548](https://github.com/sgl-project/sglang/pull/41548) | merged | [Refactor] Centralize decoder output access | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41549](https://github.com/sgl-project/sglang/pull/41549) | merged | [Refactor] Carry residual state across stage boundaries | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41551](https://github.com/sgl-project/sglang/pull/41551) | merged | [Refactor] Select reduction fusion at the consumer | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-29 | [#41553](https://github.com/sgl-project/sglang/pull/41553) | merged | [Refactor] Migrate specialized decoder and overlap boundaries | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41554](https://github.com/sgl-project/sglang/pull/41554) | merged | [Refactor] Retire the layer facade and simplify boundary internals | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41555](https://github.com/sgl-project/sglang/pull/41555) | merged | [Refactor] Rename the module to layer_boundary | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41557](https://github.com/sgl-project/sglang/pull/41557) | merged | [Refactor] Document layer boundary contracts and integration | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-30 | [#41750](https://github.com/sgl-project/sglang/pull/41750) | merged | [Refactor] Rename layer boundary protocols, contracts and helpers | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-30 | [#41751](https://github.com/sgl-project/sglang/pull/41751) | merged | [Refactor] Leave decoder stacks through final_norm(skip_empty=True) | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-30 | [#41812](https://github.com/sgl-project/sglang/pull/41812) | merged | [Refactor] Drop model placement attributes and parameters nothing reads | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-30 | [#41816](https://github.com/sgl-project/sglang/pull/41816) | merged | [Refactor] Add make_pp_layers so models stop handing their PP position down | `python/sglang/srt/models/gigachat35.py` |
| 2026-10-03 | [#42310](https://github.com/sgl-project/sglang/pull/42310) | merged | [Fix] GigaChat 3.5: apply the sandwich norms to the complete sums | `python/sglang/srt/models/gigachat35.py` |
| 2026-10-04 | [#42480](https://github.com/sgl-project/sglang/pull/42480) | merged | [Fix] GigaChat 3.5: build the stage boundaries once | `python/sglang/srt/models/gigachat35.py` |
| 2026-10-04 | [#42481](https://github.com/sgl-project/sglang/pull/42481) | merged | [Refactor] Build layer stacks in order with append_stages | `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-10-07 | [#42587](https://github.com/sgl-project/sglang/pull/42587) | merged | [Refactor] Select parallel groups for remaining model projections | `python/sglang/srt/models/gigachat35.py` |
| 2026-10-10 | [#43460](https://github.com/sgl-project/sglang/pull/43460) | merged | [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build | `python/sglang/srt/models/gigachat35.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json`, `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` |
| 2026-11-25 | [#50804](https://github.com/sgl-project/sglang/pull/50804) | merged | [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4) | `python/sglang/srt/models/gigachat35.py` |
| 2026-11-26 | [#50613](https://github.com/sgl-project/sglang/pull/50613) | merged | [Feat] gigachat4: Add GigaChat 4 support | `docs/src/snippets/configs/ai-sage/gigachat4.jsx`, `python/sglang/srt/models/gigachat4.py`, `python/sglang/srt/models/gigachat4_dflash2.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/gigachat35.py` |
| 2026-12-12 | [#57391](https://github.com/sgl-project/sglang/pull/57391) | merged | [Refactor] benchmark: Rename the three entries and remove `offline_throughput` | `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` |
| 2026-12-17 | [#58989](https://github.com/sgl-project/sglang/pull/58989) | merged | [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy | `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` |
| 2026-12-25 | [#61350](https://github.com/sgl-project/sglang/pull/61350) | merged | [Doc] docs: Unify Cookbook overviews, refine modals, tables, and HIG | `docs/cards/providers/gigachat-dark.svg`, `docs/cards/providers/gigachat-light.svg` |

## 逐 PR diff 审计卡

### PR #14765 - Gigachat 3 tool parser and tests

- 链接: https://github.com/sgl-project/sglang/pull/14765
- 状态/时间: merged / 2026-02-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/gigachat3_detector.py`；关联提交 `74f716dbd711`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+718/-1，可读 patch 754 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/gigachat3_detector.py` added +209/-0 (209 lines); hunks: -0,0 +1,209; symbols: GigaChat3Detector, __init__, has_tool_call, detect_and_parse，涉及 `GigaChat3Detector, __init__, has_tool_call`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/gigachat3_detector.py` added +209/-0 (209 lines); hunks: -0,0 +1,209; symbols: GigaChat3Detector, __init__, has_tool_call, detect_and_parse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/gigachat3_detector.py
@@ -0,0 +1,209 @@
+import json
+import logging
+import re
+from typing import List
+from sglang.srt.entrypoints.openai.protocol import Tool
+from sglang.srt.function_call.base_format_detector import BaseFormatDetector
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/gigachat3_detector.py` added +209/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/gigachat3_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19886 - Add gigachat3.1 parser

- 链接: https://github.com/sgl-project/sglang/pull/19886
- 状态/时间: merged / 2026-03-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/gigachat3_detector.py`；关联提交 `30a35ecd9022`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+135/-13，可读 patch 194 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/gigachat3_detector.py` modified +6/-13 (19 lines); hunks: -14,12 +14,12; -45,7 +45,7 @@ def __init__(self) -> None:; symbols: __init__, has_tool_call, detect_and_parse, parse_streaming_increment，涉及 `__init__, has_tool_call, detect_and_parse`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/gigachat3_detector.py` modified +6/-13 (19 lines); hunks: -14,12 +14,12; -45,7 +45,7 @@ def __init__(self) -> None:; symbols: __init__, has_tool_call, detect_and_parse, parse_streaming_increment
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/gigachat3_detector.py
@@ -14,12 +14,12 @@
-    r"function call<\|role_sep\|>\n(.*)",
+    r"(?:function call<\|role_sep\|>\n|<\|function_call\|>)(.*)",
-    r"^(.*?)<\|message_sep\|>",
+    r"^(.*?)(?:<\|message_sep\|>|<\|function_call\|>)",
@@ -45,7 +45,7 @@ def __init__(self) -> None:
-        return "function call<|role_sep|>\n" in text
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/gigachat3_detector.py` modified +6/-13
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/gigachat3_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29189 - [Feature] Gigachat 3.5 support

- 链接: https://github.com/sgl-project/sglang/pull/29189
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/gigachat35.py`, `python/sglang/srt/configs/gigachat35.py`, `python/sglang/srt/function_call/gigachat35_detector.py`, `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `b63f8416b3b7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+1366/-7，可读 patch 1529 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: GigaChat35GatedRMSNorm, __init__, _norm_gate, forward，涉及 `GigaChat35GatedRMSNorm, __init__, _norm_gate`；`python/sglang/srt/configs/gigachat35.py` added +252/-0 (252 lines); hunks: -0,0 +1,252; symbols: GigaChat35Config, __init__, _resolve_layer_types, layers_block_type，涉及 `GigaChat35Config, __init__, _resolve_layer_types`；`python/sglang/srt/models/gigachat35_mtp.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: GigaChat35ModelNextN, __init__, forward, GigaChat35ForCausalLMNextN，涉及 `GigaChat35ModelNextN, __init__, forward`；`python/sglang/srt/function_call/gigachat35_detector.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: _strip_trailing_markers, _parse_gcml_invoke_body, GigaChat35Detector, __init__，涉及 `_strip_trailing_markers, _parse_gcml_invoke_body, GigaChat35Detector`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: GigaChat35GatedRMSNorm, __init__, _norm_gate, forward
  - `python/sglang/srt/configs/gigachat35.py` added +252/-0 (252 lines); hunks: -0,0 +1,252; symbols: GigaChat35Config, __init__, _resolve_layer_types, layers_block_type
  - `python/sglang/srt/models/gigachat35_mtp.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: GigaChat35ModelNextN, __init__, forward, GigaChat35ForCausalLMNextN
  - `python/sglang/srt/function_call/gigachat35_detector.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: _strip_trailing_markers, _parse_gcml_invoke_body, GigaChat35Detector, __init__
  - `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` added +26/-0 (26 lines); hunks: -0,0 +1,26; symbols: _gigachat35_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -0,0 +1,668 @@
+"""GigaChat 3.5 model.
+GigaChat 3.5 is a DeepSeek-V3-style model (MLA attention + DeepSeek MoE) with a
+*hybrid* attention stack: most layers use a Qwen3-Next Gated-Delta-Net (GDN)
+linear-attention block, while a periodic subset use full MLA attention. On top of
+the DeepSeek base it adds:
+  * gated RMSNorm (optionally zero-centered) with a low-rank gating bottleneck,
diff -- python/sglang/srt/configs/gigachat35.py
@@ -0,0 +1,252 @@
+from __future__ import annotations
+from typing import Optional
+import torch
+from transformers.configuration_utils import PretrainedConfig
+from sglang.srt.configs.mamba_utils import (
+    Mamba2CacheParams,
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -0,0 +1,214 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` added +668/-0; `python/sglang/srt/configs/gigachat35.py` added +252/-0; `python/sglang/srt/models/gigachat35_mtp.py` added +214/-0; `python/sglang/srt/function_call/gigachat35_detector.py` added +151/-0; `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` added +26/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/configs/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40342 - Deprecate the parallel getters the context answers, and ratchet them shut

- 链接: https://github.com/sgl-project/sglang/pull/40342
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `73f071db52e8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+935/-503，可读 patch 2464 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +2/-3 (5 lines); hunks: -23,7 +23,6; -515,7 +514,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/gigachat35_mtp.py` modified +1/-2 (3 lines); hunks: -18,7 +18,6; -140,7 +139,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +2/-3 (5 lines); hunks: -23,7 +23,6; -515,7 +514,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-2 (3 lines); hunks: -18,7 +18,6; -140,7 +139,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -23,7 +23,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -515,7 +514,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
@@ -605,7 +604,7 @@ def __init__(
-        self.pp_group = get_pp_group()
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,7 +18,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -140,7 +139,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +2/-3; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40971 - [Refactor] Trim server configuration and runtime context comments

- 链接: https://github.com/sgl-project/sglang/pull/40971
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/gigachat35.py`；关联提交 `f766397f2eda`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+256/-1199，可读 patch 2483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/gigachat35.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for gigachat35.
-Architectures: GigaChat35ForCausalLM, GigaChat35ForCausalLMNextN.
-"""
+"""Config-time override declarations for gigachat35."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41252 - [Refactor] Choose prepare_attn / prepare_mlp steps and fused kernels at construction

- 链接: https://github.com/sgl-project/sglang/pull/41252
- 状态/时间: merged / 2026-09-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `8fc3ce48da1c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+744/-560，可读 patch 1640 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +6/-2 (8 lines); hunks: -438,8 +438,12 @@ def __init__(; symbols: __init__, _is_layer_sparse，涉及 `__init__, _is_layer_sparse`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +6/-2 (8 lines); hunks: -438,8 +438,12 @@ def __init__(; symbols: __init__, _is_layer_sparse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -438,8 +438,12 @@ def __init__(
-        self.layer_communicator.input_layernorm = attn_prepare_layernorm
-        self.layer_communicator.post_attention_layernorm = mlp_prepare_layernorm
+        # The communicator chooses its fused steps from its norms when built.
+        self.layer_communicator = self._build_layer_communicator(
+            input_layernorm=attn_prepare_layernorm,
+            post_attention_layernorm=mlp_prepare_layernorm,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +6/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41254 - [Refactor] Declare at construction the layers whose FFN completes its own reduction

- 链接: https://github.com/sgl-project/sglang/pull/41254
- 状态/时间: merged / 2026-09-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `35b369ebba2c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+108/-124，可读 patch 573 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +4/-11 (15 lines); hunks: -37,7 +37,7; -443,6 +443,7 @@ def __init__(; symbols: __init__, _is_layer_sparse, forward，涉及 `__init__, _is_layer_sparse, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +4/-11 (15 lines); hunks: -37,7 +37,7; -443,6 +443,7 @@ def __init__(; symbols: __init__, _is_layer_sparse, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -37,7 +37,7 @@
-from sglang.srt.runtime_context import get_forward, get_parallel
+from sglang.srt.runtime_context import get_parallel
@@ -443,6 +443,7 @@ def __init__(
+            allow_deferred_ffn_reduction=False,
@@ -486,24 +487,16 @@ def forward(
-        mlp_reduce_scatter = self.layer_communicator.should_use_reduce_scatter(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +4/-11
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41438 - [Refactor] Choose every layer's boundaries from declarations and remove the scatter-mode selection

- 链接: https://github.com/sgl-project/sglang/pull/41438
- 状态/时间: merged / 2026-09-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `427c9e05c165`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+345/-1143，可读 patch 2075 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +3/-1 (4 lines); hunks: -479,7 +479,9 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +3/-1 (4 lines); hunks: -479,7 +479,9 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -479,7 +479,9 @@ def forward(
-                layer_scatter_modes=self.layer_scatter_modes,
+                input_on_attention_tp_slices=(
+                    self.layer_communicator.input_on_attention_tp_slices
+                ),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41118 - [Docs] Add GigaChat 3.5 and GigaChat 3.5 Reasoning cookbook pages

- 链接: https://github.com/sgl-project/sglang/pull/41118
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` 等 6 个文件；关联提交 `b95329a74d26`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+967/-0，可读 patch 987 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` added +241/-0 (241 lines); hunks: -0,0 +1,241；`docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` added +234/-0 (234 lines); hunks: -0,0 +1,234；`docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` added +232/-0 (232 lines); hunks: -0,0 +1,232；`docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` added +44/-0 (44 lines); hunks: -0,0 +1,44。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` added +241/-0 (241 lines); hunks: -0,0 +1,241
  - `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` added +234/-0 (234 lines); hunks: -0,0 +1,234
  - `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` added +232/-0 (232 lines); hunks: -0,0 +1,232
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` added +44/-0 (44 lines); hunks: -0,0 +1,44
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` added +41/-0 (41 lines); hunks: -0,0 +1,41
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx
@@ -0,0 +1,241 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr` literals — engine injects them.
+//
+// `{{MODEL_NAME}}` resolves to `modelNames` below (HF repo under the ai-sage org).
+// Sibling page: gigachat3.5.jsx. Keep the shared recipe flags in sync between the two configs.
+export const config = {
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5.jsx
@@ -0,0 +1,234 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr` literals — engine injects them.
+//
+// `{{MODEL_NAME}}` resolves to `modelNames` below (HF repo under the ai-sage org).
+// Sibling page: gigachat3.5-reasoning.jsx. Keep the shared recipe flags in sync between the two configs.
+export const config = {
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx
@@ -0,0 +1,232 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` added +241/-0; `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` added +234/-0; `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` added +232/-0; `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` added +44/-0; `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` added +41/-0; `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` added +162/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #41548 - [Refactor] Centralize decoder output access

- 链接: https://github.com/sgl-project/sglang/pull/41548
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `6f72cc3b642c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 52 个文件，+750/-298，可读 patch 2013 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +7/-2 (9 lines); hunks: -561,8 +561,9 @@ def forward(; -580,6 +581,10 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/gigachat35_mtp.py` modified +6/-2 (8 lines); hunks: -115,10 +115,14 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +7/-2 (9 lines); hunks: -561,8 +561,9 @@ def forward(; -580,6 +581,10 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +6/-2 (8 lines); hunks: -115,10 +115,14 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -561,8 +561,9 @@ def forward(
-            hidden_states = pp_proxy_tensors["hidden_states"]
-            residual = pp_proxy_tensors["residual"]
+            hidden_states, residual = self.layers[
+                self.start_layer
+            ].layer_communicator.from_pp(pp_proxy_tensors)
@@ -580,6 +581,10 @@ def forward(
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -115,10 +115,14 @@ def forward(
+        hidden_states, residual = self.decoder.layer_communicator.finish_layer_stack(
+            hidden_states, residual, forward_batch
+        )
-            hidden_states_before_norm = (
-                hidden_states if residual is None else hidden_states + residual
+            hidden_states_before_norm = self.decoder.layer_communicator.snapshot(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +7/-2; `python/sglang/srt/models/gigachat35_mtp.py` modified +6/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41549 - [Refactor] Carry residual state across stage boundaries

- 链接: https://github.com/sgl-project/sglang/pull/41549
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `42f58b4da700`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 73 个文件，+1599/-239，可读 patch 3840 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +3/-2 (5 lines); hunks: -24,6 +24,7; -558,12 +559,12 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1 (3 lines); hunks: -18,6 +18,7; -106,7 +107,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +3/-2 (5 lines); hunks: -24,6 +24,7; -558,12 +559,12 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1 (3 lines); hunks: -18,6 +18,7; -106,7 +107,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -24,6 +24,7 @@
+from sglang.srt.layers.communicator.residual import batch as residual_batch
@@ -558,12 +559,12 @@ def forward(
-            residual = None
+            residual = residual_batch.start(forward_batch)
-            ].layer_communicator.from_pp(pp_proxy_tensors)
+            ].layer_communicator.from_pp(pp_proxy_tensors, forward_batch)
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,6 +18,7 @@
+from sglang.srt.layers.communicator.residual import batch as residual_batch
@@ -106,7 +107,7 @@ def forward(
-        residual = None
+        residual = residual_batch.start(forward_batch)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +3/-2; `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41551 - [Refactor] Select reduction fusion at the consumer

- 链接: https://github.com/sgl-project/sglang/pull/41551
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `acffb0d20d4e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+639/-396，可读 patch 2029 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +6/-1 (7 lines); hunks: -584,7 +584,12 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +6/-1 (7 lines); hunks: -584,7 +584,12 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -584,7 +584,12 @@ def forward(
-        ].layer_communicator.finish_layer_stack(hidden_states, residual, forward_batch)
+        ].layer_communicator.finish_layer_stack(
+            hidden_states,
+            residual,
+            forward_batch,
+            preserve_declared=not self.pp_group.is_last_rank,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +6/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41553 - [Refactor] Migrate specialized decoder and overlap boundaries

- 链接: https://github.com/sgl-project/sglang/pull/41553
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `9b89b9623025`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 61 个文件，+1727/-2035，可读 patch 6935 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +31/-45 (76 lines); hunks: -24,6 +24,7; -133,7 +134,7 @@ class GigaChat35PassthroughNorm(nn.Module):; symbols: GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm, __init__，涉及 `GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm`；`python/sglang/srt/models/gigachat35_mtp.py` modified +9/-13 (22 lines); hunks: -82,7 +82,7 @@ def forward(; -107,28 +107,24 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +31/-45 (76 lines); hunks: -24,6 +24,7; -133,7 +134,7 @@ class GigaChat35PassthroughNorm(nn.Module):; symbols: GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm, __init__
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +9/-13 (22 lines); hunks: -82,7 +82,7 @@ def forward(; -107,28 +107,24 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -24,6 +24,7 @@
+from sglang.srt.layers.communicator.output import OutputTransform
@@ -133,7 +134,7 @@ class GigaChat35PassthroughNorm(nn.Module):
-    LayerCommunicator's prepare-step bookkeeping still works.
+    attention boundary receives the folded residual.
@@ -153,10 +154,10 @@ def forward(
-    Replaces the LayerCommunicator's ``post_attention_layernorm`` slot so the
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -82,7 +82,7 @@ def forward(
-    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
+    ) -> torch.Tensor:
@@ -107,28 +107,24 @@ def forward(
-        residual = residual_batch.start(forward_batch)
-        hidden_states, residual = self.decoder(
+        residual_batch.start(forward_batch)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +31/-45; `python/sglang/srt/models/gigachat35_mtp.py` modified +9/-13
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41554 - [Refactor] Retire the layer facade and simplify boundary internals

- 链接: https://github.com/sgl-project/sglang/pull/41554
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `701213c867a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 101 个文件，+3076/-6027，可读 patch 13073 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +1/-1 (2 lines); hunks: -583,7 +583,7 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -115,7 +115,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-1 (2 lines); hunks: -583,7 +583,7 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -115,7 +115,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -583,7 +583,7 @@ def forward(
-        hidden_states = residual_batch.finish(hidden_states, forward_batch)
+        hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -115,7 +115,7 @@ def forward(
-        hidden_states = residual_batch.finish(hidden_states, forward_batch)
+        hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-1; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41555 - [Refactor] Rename the module to layer_boundary

- 链接: https://github.com/sgl-project/sglang/pull/41555
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `de9f850b36db`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 124 个文件，+810/-803，可读 patch 4630 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +10/-10 (20 lines); hunks: -23,9 +23,9; -441,7 +441,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`；`python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +10/-10 (20 lines); hunks: -23,9 +23,9; -441,7 +441,7 @@ def __init__(; symbols: __init__, forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -23,9 +23,9 @@
-from sglang.srt.layers.communicator import get_attn_tp_context
-from sglang.srt.layers.communicator.output import OutputTransform
-from sglang.srt.layers.communicator.residual import batch as residual_batch
+from sglang.srt.layers.layer_boundary import get_attn_tp_context
+from sglang.srt.layers.layer_boundary.output import OutputTransform
+from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,7 +18,7 @@
-from sglang.srt.layers.communicator.residual import batch as residual_batch
+from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +10/-10; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41557 - [Refactor] Document layer boundary contracts and integration

- 链接: https://github.com/sgl-project/sglang/pull/41557
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `6dad1524901d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+966/-137，可读 patch 1652 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +1/-1 (2 lines); hunks: -440,7 +440,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-1 (2 lines); hunks: -440,7 +440,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -440,7 +440,7 @@ def __init__(
-        # The communicator chooses its fused steps from its norms when built.
+        # The stage boundaries choose their fused steps from their norms when built.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41750 - [Refactor] Rename layer boundary protocols, contracts and helpers

- 链接: https://github.com/sgl-project/sglang/pull/41750
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `01b5f572b7b6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 109 个文件，+2240/-2243，可读 patch 11748 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +4/-4 (8 lines); hunks: -484,9 +484,7 @@ def forward(; -586,7 +584,9 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -122,7 +122,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +4/-4 (8 lines); hunks: -484,9 +484,7 @@ def forward(; -586,7 +584,9 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -122,7 +122,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -484,9 +484,7 @@ def forward(
-                input_on_attention_tp_slices=(
-                    self.attn_boundary.input_on_attention_tp_slices
-                ),
+                input_on_attn_tp_slices=(self.attn_boundary.input_on_attn_tp_slices),
@@ -586,7 +584,9 @@ def forward(
-            hidden_states = residual_batch.norm(hidden_states, forward_batch, self.norm)
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -122,7 +122,7 @@ def forward(
-            hidden_states = residual_batch.norm(
+            hidden_states = residual_batch.final_norm(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +4/-4; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41751 - [Refactor] Leave decoder stacks through final_norm(skip_empty=True)

- 链接: https://github.com/sgl-project/sglang/pull/41751
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `ea855f0daf9f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+50/-89，可读 patch 251 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +3/-6 (9 lines); hunks: -581,12 +581,9 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +3/-6 (9 lines); hunks: -581,12 +581,9 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -581,12 +581,9 @@ def forward(
-        hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
-        if hidden_states.shape[0] != 0:
-            hidden_states = residual_batch.final_norm(
-                hidden_states, forward_batch, self.norm
-            )
+        hidden_states = residual_batch.final_norm(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +3/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41812 - [Refactor] Drop model placement attributes and parameters nothing reads

- 链接: https://github.com/sgl-project/sglang/pull/41812
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `a09aedf1ca5e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+1/-124，可读 patch 765 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +0/-1 (1 lines); hunks: -598,7 +598,6 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/gigachat35_mtp.py` modified +0/-1 (1 lines); hunks: -141,7 +141,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +0/-1 (1 lines); hunks: -598,7 +598,6 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +0/-1 (1 lines); hunks: -141,7 +141,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -598,7 +598,6 @@ def __init__(
-        self.tp_size = get_parallel().tp_size
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -141,7 +141,6 @@ def __init__(
-        self.tp_size = get_parallel().tp_size
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +0/-1; `python/sglang/srt/models/gigachat35_mtp.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41816 - [Refactor] Add make_pp_layers so models stop handing their PP position down

- 链接: https://github.com/sgl-project/sglang/pull/41816
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `e7f6a9931363`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 50 个文件，+183/-192，可读 patch 1334 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +2/-4 (6 lines); hunks: -40,7 +40,7; -525,7 +525,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +2/-4 (6 lines); hunks: -40,7 +40,7; -525,7 +525,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -40,7 +40,7 @@
-from sglang.srt.utils import BumpAllocator, add_prefix, make_layers
+from sglang.srt.utils import BumpAllocator, add_prefix, make_pp_layers
@@ -525,7 +525,7 @@ def __init__(
-        self.layers, self.start_layer, self.end_layer = make_layers(
+        self.layers, self.start_layer, self.end_layer = make_pp_layers(
@@ -534,8 +534,6 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42310 - [Fix] GigaChat 3.5: apply the sandwich norms to the complete sums

- 链接: https://github.com/sgl-project/sglang/pull/42310
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `f85c2c492307`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+20/-26，可读 patch 109 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +16/-24 (40 lines); hunks: -130,7 +130,8 @@ def build_norm(; -146,44 +147,33 @@ def forward(; symbols: build_norm, GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm，涉及 `build_norm, GigaChat35PassthroughNorm, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +16/-24 (40 lines); hunks: -130,7 +130,8 @@ def build_norm(; -146,44 +147,33 @@ def forward(; symbols: build_norm, GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -130,7 +130,8 @@ def build_norm(
-    """Identity norm with the fused residual-add convention.
+    """Identity norm with the norm calling convention: ``forward(x)`` returns
+    ``x``, ``forward(x, residual)`` returns ``(residual + x, residual + x)``.
@@ -146,44 +147,33 @@ def forward(
-            return x, x
+            return x
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +16/-24
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42480 - [Fix] GigaChat 3.5: build the stage boundaries once

- 链接: https://github.com/sgl-project/sglang/pull/42480
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `a99567ab7404`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+176/-5，可读 patch 203 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +1/-0 (1 lines); hunks: -365,6 +365,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-0 (1 lines); hunks: -365,6 +365,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -365,6 +365,7 @@ def __init__(
+            build_stages=False,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42481 - [Refactor] Build layer stacks in order with append_stages

- 链接: https://github.com/sgl-project/sglang/pull/42481
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `1f299e9f2f34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 96 个文件，+1848/-1293，可读 patch 5539 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35_mtp.py` modified +10/-8 (18 lines); hunks: -18,6 +18,7; -64,14 +65,15 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +10/-8 (18 lines); hunks: -18,6 +18,7; -64,14 +65,15 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,6 +18,7 @@
+from sglang.srt.layers.layer_boundary import layer_stack
@@ -64,14 +65,15 @@ def __init__(
-        self.decoder = GigaChat35DecoderLayer(
-            config=config,
-            layer_id=0,
-            quant_config=quant_config,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35_mtp.py` modified +10/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42587 - [Refactor] Select parallel groups for remaining model projections

- 链接: https://github.com/sgl-project/sglang/pull/42587
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `267e34516cae`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+2598/-275，可读 patch 3931 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +1/-2 (3 lines); hunks: -296,8 +296,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-2 (3 lines); hunks: -296,8 +296,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -296,8 +296,7 @@ def __init__(
-                tp_rank=get_parallel().attn_tp_rank,
-                tp_size=get_parallel().attn_tp_size,
+                parallel_group="attn_tp",
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43460 - [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build

- 链接: https://github.com/sgl-project/sglang/pull/43460
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `234ccba7f625`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 65 个文件，+1404/-1072，可读 patch 4300 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +45/-16 (61 lines); hunks: -410,9 +410,7 @@ def __init__(; -434,25 +432,55 @@ def __init__(; symbols: __init__, _norm_placement, stage_facts, _is_layer_sparse，涉及 `__init__, _norm_placement, stage_facts`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +45/-16 (61 lines); hunks: -410,9 +410,7 @@ def __init__(; -434,25 +432,55 @@ def __init__(; symbols: __init__, _norm_placement, stage_facts, _is_layer_sparse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -410,9 +410,7 @@ def __init__(
-        layernorm_type = getattr(config, "layernorm_type", "pre")
-        self._use_pre = layernorm_type in ("pre", "pre_post")
-        self._use_post = layernorm_type in ("post", "pre_post")
+        self._use_pre, self._use_post = self._norm_placement(config)
@@ -434,25 +432,55 @@ def __init__(
+            post_self_attn_layernorm=self.post_self_attn_layernorm,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +45/-16
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- 链接: https://github.com/sgl-project/sglang/pull/47990
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `5bffd7427425`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 648 个文件，+1559/-3192，可读 patch 13111 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {；`docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {；`python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -18,6 +18,7; -33,7 +34,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {
  - `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -18,6 +18,7; -33,7 +34,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx
@@ -50,7 +50,7 @@ export const config = {
-`python3 -m sglang.bench_serving \\
+`python3 -m sglang.benchmark.serving \\
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5.jsx
@@ -50,7 +50,7 @@ export const config = {
-`python3 -m sglang.bench_serving \\
+`python3 -m sglang.benchmark.serving \\
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,6 +18,7 @@
+from sglang.srt.configs.gigachat35 import GigaChat35Config
@@ -33,7 +34,6 @@
-    GigaChat35Config,
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1; `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +3/-1 (4 lines); hunks: -30,6 +30,8; -40,7 +42,7；`python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1 (3 lines); hunks: -23,6 +23,7; -39,7 +40,7; symbols: GigaChat35ModelNextN，涉及 `GigaChat35ModelNextN`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +3/-1 (4 lines); hunks: -30,6 +30,8; -40,7 +42,7
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1 (3 lines); hunks: -23,6 +23,7; -39,7 +40,7; symbols: GigaChat35ModelNextN
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -30,6 +30,8 @@
+from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.layer_list import make_pp_layers
@@ -40,7 +42,7 @@
-from sglang.srt.utils import BumpAllocator, add_prefix, make_pp_layers
+from sglang.srt.utils import BumpAllocator
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -23,6 +23,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -39,7 +40,7 @@
-from sglang.srt.utils import BumpAllocator, add_prefix
+from sglang.srt.utils import BumpAllocator
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +3/-1; `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- 链接: https://github.com/sgl-project/sglang/pull/50106
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json`, `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json`；关联提交 `b1970bc473cf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 139 个文件，+1357/-137，可读 patch 1738 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json` added +6/-0 (6 lines); hunks: -0,0 +1,6；`python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6。
- 代码 diff 细节:
  - `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
  - `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
- 关键代码摘录:

```diff
diff -- python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json
@@ -0,0 +1,6 @@
+[
+  {"hw":"h100","mode":"high-throughput","verified":"verified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning#hw=h100&varian
+  {"hw":"h100","mode":"low-latency","verified":"verified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning#hw=h100&variant=de
+  {"hw":"h200","mode":"high-throughput","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning#hw=h200&vari
+  {"hw":"h200","mode":"low-latency","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning#hw=h200&variant=
+]
diff -- python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json
@@ -0,0 +1,6 @@
+[
+  {"hw":"h100","mode":"high-throughput","verified":"verified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5#hw=h100&variant=default&
+  {"hw":"h100","mode":"low-latency","verified":"verified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5#hw=h100&variant=default&quan
+  {"hw":"h200","mode":"high-throughput","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5#hw=h200&variant=defaul
+  {"hw":"h200","mode":"low-latency","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5#hw=h200&variant=default&qu
+]
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json` added +6/-0; `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` added +6/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json`, `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50804 - [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4)

- 链接: https://github.com/sgl-project/sglang/pull/50804
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/gigachat35.py`；关联提交 `b1ef3a60797a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 311 个文件，+3324/-5988，可读 patch 15825 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/gigachat35.py` modified +1/-7 (8 lines); hunks: -317,11 +317,7 @@ def _o_proj_gate_hook(self, module, args):; -404,8 +400,6 @@ def __init__(; symbols: _o_proj_gate_hook, dispatch_attn_forward_method, __init__，涉及 `_o_proj_gate_hook, dispatch_attn_forward_method, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-7 (8 lines); hunks: -317,11 +317,7 @@ def _o_proj_gate_hook(self, module, args):; -404,8 +400,6 @@ def __init__(; symbols: _o_proj_gate_hook, dispatch_attn_forward_method, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -317,11 +317,7 @@ def _o_proj_gate_hook(self, module, args):
-        fused = [
-            getattr(AF, name, None)
-            for name in ("MLA_FUSED_ROPE", "MLA_FUSED_ROPE_ROCM", "MLA_FUSED_ROPE_CPU")
-        ]
-        if method in [m for m in fused if m is not None]:
+        if method in (AF.MLA_FUSED_ROPE_ROCM, AF.MLA_FUSED_ROPE_CPU):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/gigachat35.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50613 - [Feat] gigachat4: Add GigaChat 4 support

- 链接: https://github.com/sgl-project/sglang/pull/50613
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`, `docs/src/snippets/configs/ai-sage/gigachat4-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat4.jsx` 等 16 个文件；关联提交 `7f00b8e55bac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 46 个文件，+1958/-67，可读 patch 2674 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ai-sage/gigachat4.jsx` added +233/-0 (233 lines); hunks: -0,0 +1,233；`python/sglang/srt/models/gigachat4.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: GigaChat4DecoderLayer, __init__, forward, GigaChat4Model，涉及 `GigaChat4DecoderLayer, __init__, forward`；`python/sglang/srt/models/gigachat4_dflash2.py` added +111/-0 (111 lines); hunks: -0,0 +1,111; symbols: GigaChat4DFlash2SiluAndMul, __init__, forward, GigaChat4DFlash2Attention，涉及 `GigaChat4DFlash2SiluAndMul, __init__, forward`；`test/registered/unit/function_call/test_gigachat4_detector.py` added +107/-0 (107 lines); hunks: -0,0 +1,107; symbols: invoke, TestGigaChat4Detector, setUp, _assert_parses，涉及 `invoke, TestGigaChat4Detector, setUp`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ai-sage/gigachat4.jsx` added +233/-0 (233 lines); hunks: -0,0 +1,233
  - `python/sglang/srt/models/gigachat4.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: GigaChat4DecoderLayer, __init__, forward, GigaChat4Model
  - `python/sglang/srt/models/gigachat4_dflash2.py` added +111/-0 (111 lines); hunks: -0,0 +1,111; symbols: GigaChat4DFlash2SiluAndMul, __init__, forward, GigaChat4DFlash2Attention
  - `test/registered/unit/function_call/test_gigachat4_detector.py` added +107/-0 (107 lines); hunks: -0,0 +1,107; symbols: invoke, TestGigaChat4Detector, setUp, _assert_parses
  - `python/sglang/srt/configs/gigachat4.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: GigaChat4Config, __init__
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/ai-sage/gigachat4.jsx
@@ -0,0 +1,233 @@
+// H100: two nodes, TP16. H200: one node, TP8; not yet validated.
+// FP8 target; DFlash2 uses a separate BF16 draft. Measurements: gigachat4-benchmarks.jsx.
+export const config = {
+  modelName: "GigaChat 4",
+  supportedHardware: ["h100", "h200"],
+  variants: [{ id: "default", label: "Default" }],
diff -- python/sglang/srt/models/gigachat4.py
@@ -0,0 +1,216 @@
+"""GigaChat 4 model.
+Built on GigaChat 3.5 layers, norms and attention gates. DSA is enabled by the
+model config and implemented by the inherited DeepSeek attention;
+LogitsProcessor applies the configured final-logit soft-capping.
+The decoder adapts DSA attention outputs and NextN flags for MTP. The model
+also supports auxiliary hidden-state capture for DFlash.
diff -- python/sglang/srt/models/gigachat4_dflash2.py
@@ -0,0 +1,111 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ai-sage/gigachat4.jsx` added +233/-0; `docs/src/snippets/configs/ai-sage/gigachat4-benchmarks.jsx` added +44/-0
  - runtime: `python/sglang/srt/models/gigachat4.py` added +216/-0; `python/sglang/srt/models/gigachat4_dflash2.py` added +111/-0; `python/sglang/srt/configs/gigachat4.py` added +89/-0; `python/sglang/srt/models/gigachat35.py` modified +34/-31; `python/sglang/srt/models/gigachat35_mtp.py` modified +62/-3
  - tests: `test/registered/unit/function_call/test_gigachat4_detector.py` added +107/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_gigachat4_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7；`docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7；`docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
  - `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
  - `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +1/-0; `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +1/-0; `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- 状态/时间: merged / 2026-12-07T22:50:30Z

加载器与模型实现以前通过 models 包取得权重名映射和自动加载器，现在统一从 model_loader.auto_loader 引入。应同时检查模块导入与使用重映射名称的权重加载。此次迁移本身不能用来估计服务速度变化。

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [改动源码: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [完整补丁 1,231 行，42 个文件，+290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- 链接: https://github.com/sgl-project/sglang/pull/57391
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `docs/src/snippets/configs/ai-sage/gigachat4.jsx`；关联提交 `c1e8dcc57aa1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 352 个文件，+8440/-8966，可读 patch 17764 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -9,7 +9,7 @@ export const benchmarks = [; -24,7 +24,7 @@ export const benchmarks = [；`docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ export const benchmarks = [；`docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {；`docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -9,7 +9,7 @@ export const benchmarks = [; -24,7 +24,7 @@ export const benchmarks = [
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ export const benchmarks = [
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {
  - `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {
  - `docs/src/snippets/configs/ai-sage/gigachat4.jsx` modified +1/-1 (2 lines); hunks: -21,7 +21,7 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx
@@ -9,7 +9,7 @@ export const benchmarks = [
-    // different number until the cell is re-measured with it — 0.959. Speed: bench_serving random
+    // different number until the cell is re-measured with it — 0.959. Speed: server_traffic random
@@ -24,7 +24,7 @@ export const benchmarks = [
-    // identical to the non-speculative cell. Speed: bench_serving random ISL 8192 / OSL 1024,
+    // identical to the non-speculative cell. Speed: server_traffic random ISL 8192 / OSL 1024,
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx
@@ -11,7 +11,7 @@ export const benchmarks = [
-    // different number until the cell is re-measured with it — 0.963. Speed: bench_serving random
+    // different number until the cell is re-measured with it — 0.963. Speed: server_traffic random
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx
@@ -50,7 +50,7 @@ export const config = {
-`python3 -m sglang.benchmark.serving \\
+`python3 -m sglang.benchmark.server_traffic \\
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5.jsx
@@ -50,7 +50,7 @@ export const config = {
-`python3 -m sglang.benchmark.serving \\
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` modified +2/-2; `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` modified +1/-1; `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1; `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1; `docs/src/snippets/configs/ai-sage/gigachat4.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +3/-0 (3 lines); hunks: -2,8 +2,11
- `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +3/-0 (3 lines); hunks: -2,8 +2,11
- `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: GigaChat 4

```diff
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx
@@ -2,8 +2,11 @@
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx
@@ -2,8 +2,11 @@
+capabilities: [moe, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx
@@ -3,8 +3,11 @@ title: GigaChat 4
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
```

### PR #58989 - [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy

- 链接: https://github.com/sgl-project/sglang/pull/58989
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`；关联提交 `6db9b2958649`
- 自动提取（不是人工审计）: GitHub files API，268 个文件，+17824/-17086，可读补丁 38126 行。

- `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +2/-2 (4 lines); hunks: -1,6 +1,6; -18,7 +18,7 @@ For all installation methods and hardware platforms, see the [...

```diff
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx
@@ -1,6 +1,6 @@
-description: "Deploy GigaChat 4 with SGLang — the 708B-A41B hybrid DeepSeek Sparse Attention (DSA) + Gated DeltaNet (GDN) Mixture-of-Experts model. Deployment recipes and OpenAI-c
+description: "Deploy GigaChat 4 with SGLang: the 708B-A41B hybrid DeepSeek Sparse Attention (DSA) + Gated DeltaNet (GDN) Mixture-of-Experts model. Deployment recipes and OpenAI-co
@@ -18,7 +18,7 @@ For all installation methods and hardware platforms, see the [SGLang installatio
-GigaChat 4 supports both **instant** and **reasoning** modes in the same checkpoint, selected per request. Pick your hardware and serving strategy to generate the launch command:
+GigaChat 4 supports both **instant** and **reasoning** modes in the same checkpoint, selected per request. The [GigaChat blog](https://giga.chat/blog/en) provides live updates on
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- 链接: https://github.com/sgl-project/sglang/pull/58324
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `docs/src/snippets/configs/ai-sage/gigachat4.jsx`；关联提交 `7ee124b5277c`
- 自动提取（不是人工审计）: GitHub files API，57 个文件，+158/-136，可读补丁 846 行。

- `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +2/-2 (4 lines); hunks: -32,10 +32,10 @@ Then run the **Python** output of the command panel below.
- `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +2/-2 (4 lines); hunks: -73,8 +73,8 @@ sgl-eval run gsm8k \\
- `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +2/-2 (4 lines); hunks: -73,8 +73,8 @@ sgl-eval run gsm8k \\
- `docs/src/snippets/configs/ai-sage/gigachat4.jsx` modified +1/-1 (2 lines); hunks: -26,7 +26,7 @@ export const config = {
- `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +2/-2 (4 lines); hunks: -32,10 +32,10 @@ Then run the **Python** output of the command panel below.
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx
@@ -32,10 +32,10 @@ Then run the **Python** output of the command panel below.
-<Note>No released `lmsysorg/sglang` tag carries GigaChat 3.5 yet. The nightly `lmsysorg/sglang:dev` is rebuilt from `main` and carries the model in builds after 2026-09-21, but th
+<Note>No released `lmsysorg/sglang` tag carries GigaChat 3.5 yet. The nightly `lmsysorg/sglang-nightly:dev` is rebuilt from `main` and carries the model in builds after 2026-09-21
-docker pull lmsysorg/sglang:dev
+docker pull lmsysorg/sglang-nightly:dev
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx
@@ -73,8 +73,8 @@ sgl-eval run gsm8k \\
-    h100: "lmsysorg/sglang:dev",
-    h200: "lmsysorg/sglang:dev",
+    h100: "lmsysorg/sglang-nightly:dev",
+    h200: "lmsysorg/sglang-nightly:dev",
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5.jsx
@@ -73,8 +73,8 @@ sgl-eval run gsm8k \\
-    h100: "lmsysorg/sglang:dev",
-    h200: "lmsysorg/sglang:dev",
+    h100: "lmsysorg/sglang-nightly:dev",
+    h200: "lmsysorg/sglang-nightly:dev",
```

### PR #61350 - [Doc] docs: Unify Cookbook overviews, refine modals, tables, and HIG

- 链接: https://github.com/sgl-project/sglang/pull/61350
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cards/providers/gigachat-dark.svg`, `docs/cards/providers/gigachat-light.svg`；关联提交 `d9a2c2366552`
- 自动提取（不是人工审计）: GitHub files API，144 个文件，+4467/-1972，可读补丁 3540 行。

- `docs/cards/providers/gigachat-dark.svg` added +1/-0 (1 lines); hunks: -0,0 +1
- `docs/cards/providers/gigachat-light.svg` added +1/-0 (1 lines); hunks: -0,0 +1

```diff
diff -- docs/cards/providers/gigachat-dark.svg
@@ -0,0 +1 @@
+<svg xmlns="http://www.w3.org/2000/svg" viewBox="44 44 424 424" width="512.00" height="512.00"><path fill="#F5F5F5" fill-opacity=".96" fill-rule="evenodd" clip-rule="evenodd" d="M
diff -- docs/cards/providers/gigachat-light.svg
@@ -0,0 +1 @@
+<svg xmlns="http://www.w3.org/2000/svg" viewBox="44 44 424 424" width="512.00" height="512.00"><path fill="#080808" fill-opacity=".96" fill-rule="evenodd" clip-rule="evenodd" d="M
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
