# vLLM ShieldGemma 2 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `tests/models/multimodal/pooling/test_shieldgemma2.py` | [#68447](https://github.com/vllm-project/vllm/pull/68447) |
| `vllm/model_executor/models/shieldgemma2.py` | [#68447](https://github.com/vllm-project/vllm/pull/68447) |
| `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` | [#68447](https://github.com/vllm-project/vllm/pull/68447) |

## PR 覆盖总览

- Git 时间线核对至 [486a9b171d0e](https://github.com/vllm-project/vllm/commit/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e)（2026-12-07）
- git 追溯 PR 数: 1
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 1
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-11-20 | [#68447](https://github.com/vllm-project/vllm/pull/68447) | merged | [Model] Add native ShieldGemma 2 support for /classify | `tests/models/multimodal/pooling/test_shieldgemma2.py`, `vllm/model_executor/models/shieldgemma2.py`, `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` |

## 逐 PR diff 审计卡

### PR #68447 - [Model] Add native ShieldGemma 2 support for /classify

- 链接: https://github.com/vllm-project/vllm/pull/68447
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/multimodal/pooling/test_shieldgemma2.py`, `vllm/model_executor/models/shieldgemma2.py`, `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja`；关联提交 `0fda86a35419`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+254/-2，可读 patch 329 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/multimodal/pooling/test_shieldgemma2.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: render_prompt, load_hub_template, test_template_is_registered_over_the_hub_template, test_template_is_hub_template_plus_one_bos，涉及 `render_prompt, load_hub_template, test_template_is_registered_over_the_hub_template`；`vllm/model_executor/models/shieldgemma2.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: ShieldGemma2ProcessingInfo, get_hf_config, ShieldGemma2ForImageClassification，涉及 `ShieldGemma2ProcessingInfo, get_hf_config, ShieldGemma2ForImageClassification`；`vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` added +33/-0 (33 lines); hunks: -0,0 +1,33。
- 代码 diff 细节:
  - `tests/models/multimodal/pooling/test_shieldgemma2.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: render_prompt, load_hub_template, test_template_is_registered_over_the_hub_template, test_template_is_hub_template_plus_one_bos
  - `vllm/model_executor/models/shieldgemma2.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: ShieldGemma2ProcessingInfo, get_hf_config, ShieldGemma2ForImageClassification
  - `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` added +33/-0 (33 lines); hunks: -0,0 +1,33
- 关键代码摘录:

```diff
diff -- tests/models/multimodal/pooling/test_shieldgemma2.py
@@ -0,0 +1,133 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import jinja2
+import pytest
+import requests
+from transformers import ShieldGemma2Config
diff -- vllm/model_executor/models/shieldgemma2.py
@@ -0,0 +1,56 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""ShieldGemma 2 (google/shieldgemma-2-*) served natively as a classifier.
+The original checkpoint is a Gemma3 VLM whose answer is the logits of the
+"Yes" and "No" tokens at the last position. A two-way softmax over those two
+logits equals sigmoid((lm_head[Yes] - lm_head[No]) . h), so the model is a
diff -- vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja
@@ -0,0 +1,33 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/multimodal/pooling/test_shieldgemma2.py` added +133/-0
  - runtime: `vllm/model_executor/models/shieldgemma2.py` added +56/-0; `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` added +33/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/multimodal/pooling/test_shieldgemma2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
