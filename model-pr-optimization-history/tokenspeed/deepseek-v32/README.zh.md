# TokenSpeed DeepSeek V3.2 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `python/tokenspeed/runtime/models/deepseek_v32.py` | [#930](https://github.com/lightseekorg/tokenspeed/pull/930) |
| `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` | [#930](https://github.com/lightseekorg/tokenspeed/pull/930), [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259) |

## PR 覆盖总览

- Git 时间线核对至 [43493ad44cd7](https://github.com/lightseekorg/tokenspeed/commit/43493ad44cd7ae7246d04e2bff9548f9c23250df)（2026-12-07）
- git 追溯 PR 数: 2
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 2
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-08-04 | [#930](https://github.com/lightseekorg/tokenspeed/pull/930) | merged | refactor(cache): unify all KV pools on LCM addressing path | `python/tokenspeed/runtime/models/deepseek_v32.py`, `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` |
| 2026-09-01 | [#1259](https://github.com/lightseekorg/tokenspeed/pull/1259) | merged | feat(glm-5.3-flash): add day-0 serving support | `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` |

## 逐 PR diff 审计卡

### PR #930 - refactor(cache): unify all KV pools on LCM addressing path

- 链接: https://github.com/lightseekorg/tokenspeed/pull/930
- 状态/时间: merged / 2026-08-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v32.py`, `python/tokenspeed/runtime/models/deepseek_v32_nextn.py`；关联提交 `b398030093e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 65 个文件，+3085/-2388，可读 patch 8337 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v32.py` added +42/-0 (42 lines); hunks: -0,0 +1,42; symbols: name, DeepseekV32ForCausalLM，涉及 `name, DeepseekV32ForCausalLM`；`python/tokenspeed/runtime/models/deepseek_v32_nextn.py` added +37/-0 (37 lines); hunks: -0,0 +1,37; symbols: name, DeepseekV32ForCausalLMNextN，涉及 `name, DeepseekV32ForCausalLMNextN`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v32.py` added +42/-0 (42 lines); hunks: -0,0 +1,42; symbols: name, DeepseekV32ForCausalLM
  - `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` added +37/-0 (37 lines); hunks: -0,0 +1,37; symbols: name, DeepseekV32ForCausalLMNextN
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v32.py
@@ -0,0 +1,42 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/deepseek_v32_nextn.py
@@ -0,0 +1,37 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v32.py` added +42/-0; `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` added +37/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v32.py`, `python/tokenspeed/runtime/models/deepseek_v32_nextn.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1259 - feat(glm-5.3-flash): add day-0 serving support

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1259
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v32_nextn.py`；关联提交 `268f06b30e40`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 120 个文件，+18860/-814，可读 patch 22699 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7; symbols: DeepseekV32ForCausalLMNextN，涉及 `DeepseekV32ForCausalLMNextN`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7; symbols: DeepseekV32ForCausalLMNextN
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v32_nextn.py
@@ -27,7 +27,7 @@
-from tokenspeed.runtime.models.glm5_nextn import GlmMoeDsaForCausalLMNextN
+from tokenspeed.runtime.models.glm_moe_dsa_nextn import GlmMoeDsaForCausalLMNextN
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v32_nextn.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v32_nextn.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
