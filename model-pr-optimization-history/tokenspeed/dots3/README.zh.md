# TokenSpeed dots3 (dots.note) 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `python/tokenspeed/runtime/configs/dots3_note_config.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141) |
| `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141), [#3082](https://github.com/lightseekorg/tokenspeed/pull/3082), [#3614](https://github.com/lightseekorg/tokenspeed/pull/3614) |
| `python/tokenspeed/runtime/layers/attention/configs/dots3_note.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141), [#3452](https://github.com/lightseekorg/tokenspeed/pull/3452) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141), [#2741](https://github.com/lightseekorg/tokenspeed/pull/2741), [#2830](https://github.com/lightseekorg/tokenspeed/pull/2830) |
| `python/tokenspeed/runtime/models/dots3_note.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141), [#2843](https://github.com/lightseekorg/tokenspeed/pull/2843), [#3226](https://github.com/lightseekorg/tokenspeed/pull/3226), [#4014](https://github.com/lightseekorg/tokenspeed/pull/4014), [#4158](https://github.com/lightseekorg/tokenspeed/pull/4158) |
| `python/tokenspeed/runtime/models/dots3_note_nextn.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141) |
| `test/runtime/test_dots3_note_cache.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141), [#2603](https://github.com/lightseekorg/tokenspeed/pull/2603), [#2830](https://github.com/lightseekorg/tokenspeed/pull/2830), [#3082](https://github.com/lightseekorg/tokenspeed/pull/3082), [#3362](https://github.com/lightseekorg/tokenspeed/pull/3362), [#3511](https://github.com/lightseekorg/tokenspeed/pull/3511), [#3614](https://github.com/lightseekorg/tokenspeed/pull/3614), [#4014](https://github.com/lightseekorg/tokenspeed/pull/4014) |
| `test/runtime/test_dots3_note_config.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141), [#2830](https://github.com/lightseekorg/tokenspeed/pull/2830) |
| `test/runtime/test_dots3_note_model.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141), [#3226](https://github.com/lightseekorg/tokenspeed/pull/3226) |
| `test/runtime/test_dots3_note_nextn.py` | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141), [#2486](https://github.com/lightseekorg/tokenspeed/pull/2486), [#3098](https://github.com/lightseekorg/tokenspeed/pull/3098), [#4259](https://github.com/lightseekorg/tokenspeed/pull/4259) |

## PR 覆盖总览

- Git 时间线核对至 [43493ad44cd7](https://github.com/lightseekorg/tokenspeed/commit/43493ad44cd7ae7246d04e2bff9548f9c23250df)（2026-12-07）
- git 追溯 PR 数: 16
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 16
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-14 | [#2141](https://github.com/lightseekorg/tokenspeed/pull/2141) | merged | feat(model): support dots3-note-prev | `python/tokenspeed/runtime/models/dots3_note.py`, `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py`, `python/tokenspeed/runtime/models/dots3_note_nextn.py` |
| 2026-10-18 | [#2486](https://github.com/lightseekorg/tokenspeed/pull/2486) | merged | fix(spec): refuse to alias a quantized target LM head's weight into a draft | `test/runtime/test_dots3_note_nextn.py`, `python/tokenspeed/runtime/execution/factory.py` |
| 2026-10-25 | [#2603](https://github.com/lightseekorg/tokenspeed/pull/2603) | merged | feat(engine): run every engine rank on the Rust control plane (RFC 0002) | `test/runtime/test_dots3_note_cache.py`, `python/tokenspeed/runtime/entrypoints/engine.py`, `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` |
| 2026-10-27 | [#2741](https://github.com/lightseekorg/tokenspeed/pull/2741) | merged | fix(cache): resolve the PP and QCP KV cache logical-capacity issue | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` |
| 2026-10-31 | [#2830](https://github.com/lightseekorg/tokenspeed/pull/2830) | merged | refactor(cache): let each cache recipe declare its prefix granularity | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py`, `test/runtime/test_dots3_note_config.py`, `test/runtime/test_dots3_note_cache.py` |
| 2026-10-31 | [#2843](https://github.com/lightseekorg/tokenspeed/pull/2843) | merged | cleanup(models): remove dead code from the model definitions | `python/tokenspeed/runtime/models/dots3_note.py` |
| 2026-11-09 | [#3226](https://github.com/lightseekorg/tokenspeed/pull/3226) | merged | refactor(models): build the DeepSeek-V3 decoder layer on BaseDecoderLayer | `python/tokenspeed/runtime/models/dots3_note.py`, `test/runtime/test_dots3_note_model.py` |
| 2026-11-10 | [#3098](https://github.com/lightseekorg/tokenspeed/pull/3098) | merged | feat(lm-head): support tensor parallel heads across attention DP groups | `test/runtime/test_dots3_note_nextn.py`, `python/tokenspeed/runtime/layers/logits_processor.py`, `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` |
| 2026-11-14 | [#3082](https://github.com/lightseekorg/tokenspeed/pull/3082) | merged | feat(k3.1): support KV/context parallelism on gfx950 and serve startup requests | `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py`, `test/runtime/test_dots3_note_cache.py` |
| 2026-11-16 | [#3452](https://github.com/lightseekorg/tokenspeed/pull/3452) | merged | build(deps): upgrade tokenspeed-deepgemm to 2.8.2 | `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` |
| 2026-11-16 | [#3362](https://github.com/lightseekorg/tokenspeed/pull/3362) | merged | feat(pd): decode-extra-slots | `test/runtime/test_dots3_note_cache.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py`, `python/tokenspeed/runtime/layers/attention/configs/base.py` |
| 2026-11-17 | [#3511](https://github.com/lightseekorg/tokenspeed/pull/3511) | merged | build: serve the scheduler Python API from tokenspeed-engine | `test/runtime/test_dots3_note_cache.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py`, `tokenspeed-engine/python/tokenspeed_engine/scheduler.py` |
| 2026-11-19 | [#3614](https://github.com/lightseekorg/tokenspeed/pull/3614) | merged | refactor(attention): pass extend_with_prefix to the MLA prefill hook | `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py`, `test/runtime/test_dots3_note_cache.py` |
| 2026-12-01 | [#4014](https://github.com/lightseekorg/tokenspeed/pull/4014) | merged | feat(dsa): support BF16 indexer logits | `python/tokenspeed/runtime/models/dots3_note.py`, `test/runtime/test_dots3_note_cache.py` |
| 2026-12-04 | [#4158](https://github.com/lightseekorg/tokenspeed/pull/4158) | merged | feat(moe): fuse the router and the shared expert into MoEBlock | `python/tokenspeed/runtime/models/dots3_note.py` |
| 2026-12-06 | [#4259](https://github.com/lightseekorg/tokenspeed/pull/4259) | merged | perf(glm5): faster MTP draft step; fix the NextN draft embedding under TP | `test/runtime/test_dots3_note_nextn.py`, `python/tokenspeed/runtime/models/deepseek_nextn.py`, `python/tokenspeed/runtime/layers/vocab_parallel_embedding.py` |

## 逐 PR diff 审计卡

### PR #2141 - feat(model): support dots3-note-prev

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2141
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/dots3_note_config.py`, `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py`, `python/tokenspeed/runtime/layers/attention/configs/dots3_note.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` 等 11 个文件；关联提交 `14703c0756b9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+3847/-50，可读 patch 4459 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/dots3_note.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: Dots3NoteIndexer, __init__, forward, Dots3NoteAttention，涉及 `Dots3NoteIndexer, __init__, forward`；`python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` added +237/-0 (237 lines); hunks: -0,0 +1,237; symbols: Dots3NoteCacheGroupRouter, register_step_counter, Dots3NoteDSABackend, _make_dense_leaf，涉及 `Dots3NoteCacheGroupRouter, register_step_counter, Dots3NoteDSABackend`；`python/tokenspeed/runtime/models/dots3_note_nextn.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: Dots3NoteDraftAttention, forward, Dots3NoteDraftDecoderLayer, attention_cls，涉及 `Dots3NoteDraftAttention, forward, Dots3NoteDraftDecoderLayer`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` added +166/-0 (166 lines); hunks: -0,0 +1,166; symbols: Dots3NoteRecipe, layer_types, max_padding_fraction, groups，涉及 `Dots3NoteRecipe, layer_types, max_padding_fraction`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/dots3_note.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: Dots3NoteIndexer, __init__, forward, Dots3NoteAttention
  - `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` added +237/-0 (237 lines); hunks: -0,0 +1,237; symbols: Dots3NoteCacheGroupRouter, register_step_counter, Dots3NoteDSABackend, _make_dense_leaf
  - `python/tokenspeed/runtime/models/dots3_note_nextn.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: Dots3NoteDraftAttention, forward, Dots3NoteDraftDecoderLayer, attention_cls
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` added +166/-0 (166 lines); hunks: -0,0 +1,166; symbols: Dots3NoteRecipe, layer_types, max_padding_fraction, groups
  - `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: Dots3NoteTokenToKVPool, get_kv_size_bytes, get_value_buffer, set_kv_buffer
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/dots3_note.py
@@ -0,0 +1,668 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/attention/backends/dots3_note.py
@@ -0,0 +1,237 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/dots3_note_nextn.py
@@ -0,0 +1,198 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` added +668/-0; `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` added +237/-0; `python/tokenspeed/runtime/models/dots3_note_nextn.py` added +198/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` added +166/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` added +116/-0; `python/tokenspeed/runtime/layers/attention/configs/dots3_note.py` added +89/-0
  - tests: `test/runtime/test_dots3_note_cache.py` added +704/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2486 - fix(spec): refuse to alias a quantized target LM head's weight into a draft

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2486
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_dots3_note_nextn.py`；关联提交 `77bcac5f6e61`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+76/-4，可读 patch 154 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_dots3_note_nextn.py` modified +1/-1 (2 lines); hunks: -69,7 +69,7 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head，涉及 `test_draft_loader_preserves_own_embedding_and_shares_only_head`；`python/tokenspeed/runtime/execution/factory.py` modified +23/-0 (23 lines); hunks: -33,6 +33,9; -109,10 +112,30 @@ def _share_target_embed_and_head(model_runner: ModelRunner...; symbols: _share_target_embed_and_head, _refuse_aliased_quantized_head, _require_draft_embedding，涉及 `_share_target_embed_and_head, _refuse_aliased_quantized_head, _require_draft_embedding`。
- 代码 diff 细节:
  - `test/runtime/test_dots3_note_nextn.py` modified +1/-1 (2 lines); hunks: -69,7 +69,7 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head
  - `python/tokenspeed/runtime/execution/factory.py` modified +23/-0 (23 lines); hunks: -33,6 +33,9; -109,10 +112,30 @@ def _share_target_embed_and_head(model_runner: ModelRunner...; symbols: _share_target_embed_and_head, _refuse_aliased_quantized_head, _require_draft_embedding
- 关键代码摘录:

```diff
diff -- test/runtime/test_dots3_note_nextn.py
@@ -69,7 +69,7 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_head(monkeypatch):
-        lm_head=nn.Linear(4, 8, bias=False),
+        lm_head=SimpleNamespace(quant_method=None),
diff -- python/tokenspeed/runtime/execution/factory.py
@@ -33,6 +33,9 @@
+from tokenspeed.runtime.layers.logits_processor import (
+    should_apply_lm_head_quant_method,
+)
@@ -109,10 +112,30 @@ def _share_target_embed_and_head(model_runner: ModelRunner, draft_model) -> None
+        _refuse_aliased_quantized_head(model_runner.model, draft_model, head)
+def _refuse_aliased_quantized_head(target_model, draft_model, head) -> None:
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_dots3_note_nextn.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/execution/factory.py` modified +23/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_nextn.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2603 - feat(engine): run every engine rank on the Rust control plane (RFC 0002)

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2603
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_dots3_note_cache.py`；关联提交 `eb67f442377e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 400 个文件，+37838/-37392，可读 patch 79146 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_dots3_note_cache.py` modified +6/-4 (10 lines); hunks: -178,15 +178,17 @@ def test_history_and_draft_fields_share_the_planned_arena(; symbols: test_history_and_draft_fields_share_the_planned_arena，涉及 `test_history_and_draft_fields_share_the_planned_arena`；`python/tokenspeed/runtime/entrypoints/engine.py` modified +312/-121 (433 lines); hunks: -39,11 +39,13; -56,21 +58,20 @@ def _ignore_threading_atexit(*args, **kwargs) -> None:; symbols: _ignore_threading_atexit, __init__, shutdown，涉及 `_ignore_threading_atexit, __init__, shutdown`；`python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7；`python/tokenspeed/runtime/execution/model_executor.py` modified +0/-0 (0 lines)。
- 代码 diff 细节:
  - `test/runtime/test_dots3_note_cache.py` modified +6/-4 (10 lines); hunks: -178,15 +178,17 @@ def test_history_and_draft_fields_share_the_planned_arena(; symbols: test_history_and_draft_fields_share_the_planned_arena
  - `python/tokenspeed/runtime/entrypoints/engine.py` modified +312/-121 (433 lines); hunks: -39,11 +39,13; -56,21 +58,20 @@ def _ignore_threading_atexit(*args, **kwargs) -> None:; symbols: _ignore_threading_atexit, __init__, shutdown
  - `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +0/-0 (0 lines)
  - `python/tokenspeed/runtime/layers/logits_processor.py` modified +0/-0 (0 lines)
- 关键代码摘录:

```diff
diff -- test/runtime/test_dots3_note_cache.py
@@ -178,15 +178,17 @@ def test_history_and_draft_fields_share_the_planned_arena(
-            CacheTransferContract,
-        received = CacheTransferContract.from_wire_bytes(contract.to_wire_bytes())
-        for field in received.plan.fields:
+        for field in contract.plan.fields:
+            # Each field lands where its page 0 sits in the one arena.
+            assert contract.field_addresses[field.field_id] == base_addr + (
diff -- python/tokenspeed/runtime/entrypoints/engine.py
@@ -39,11 +39,13 @@
-from collections.abc import AsyncIterator, Iterator
+import time
+from collections.abc import AsyncIterator, Callable, Iterator
+from tokenspeed.runtime.metrics.relay import MetricsRelay
@@ -56,21 +58,20 @@ def _ignore_threading_atexit(*args, **kwargs) -> None:
+import zmq
diff -- python/tokenspeed/runtime/entrypoints/sglang_compat_http.py
@@ -39,7 +39,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_dots3_note_cache.py` modified +6/-4
  - runtime: `python/tokenspeed/runtime/entrypoints/engine.py` modified +312/-121; `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +1/-1; `python/tokenspeed/runtime/execution/model_executor.py` modified +0/-0; `python/tokenspeed/runtime/layers/logits_processor.py` modified +0/-0; `python/tokenspeed/runtime/multimodal/inputs.py` modified +0/-0; `tokenspeed-engine/crates/ts-wire/src/multimodal.rs` added +0/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2741 - fix(cache): resolve the PP and QCP KV cache logical-capacity issue

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2741
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py`；关联提交 `92bc207202ca`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+596/-141，可读 patch 963 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +2/-5 (7 lines); hunks: -147,11 +147,8 @@ def packing(self, groups: Sequence[CacheGroupDeclaration])...; symbols: packing, num_lcm_blocks, select_num_lcm_blocks, token_capacity，涉及 `packing, num_lcm_blocks, select_num_lcm_blocks`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +2/-5 (7 lines); hunks: -147,11 +147,8 @@ def packing(self, groups: Sequence[CacheGroupDeclaration])...; symbols: packing, num_lcm_blocks, select_num_lcm_blocks, token_capacity
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py
@@ -147,11 +147,8 @@ def packing(self, groups: Sequence[CacheGroupDeclaration]) -> Mapping[str, int]:
-    def num_lcm_blocks(self, layout: CacheLayout) -> int:
-        budgeted = self._budgeted_parents(
-            self.cache_budget_bytes - self.workspace_bytes(), layout.lcm_block_bytes
-        )
-        return self.parents_needed(layout, self.token_capacity(layout, budgeted))
+    def select_num_lcm_blocks(self, layout: CacheLayout, *, max_lcm_blocks: int) -> int:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +2/-5
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2830 - refactor(cache): let each cache recipe declare its prefix granularity

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2830
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py`, `test/runtime/test_dots3_note_cache.py`, `test/runtime/test_dots3_note_config.py`；关联提交 `73ab3056b98c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 81 个文件，+349/-369，可读 patch 2044 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +9/-4 (13 lines); hunks: -41,10 +41,19; -70,9 +79,6 @@ def groups(self) -> tuple[CacheGroupDeclaration, ...]:; symbols: Dots3NoteRecipe, prefix_granularity, layer_types, groups，涉及 `Dots3NoteRecipe, prefix_granularity, layer_types`；`test/runtime/test_dots3_note_config.py` modified +5/-8 (13 lines); hunks: -142,7 +142,6 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):; -164,9 +163,10 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):; symbols: test_checkpoint_reaches_two_group_cache, test_mtp_uses_one_swa_layer_in_the_shared_cache，涉及 `test_checkpoint_reaches_two_group_cache, test_mtp_uses_one_swa_layer_in_the_shared_cache`；`test/runtime/test_dots3_note_cache.py` modified +6/-5 (11 lines); hunks: -83,7 +83,6 @@ def _recipe(*, draft_layers: int, pd: bool):; -224,11 +223,13 @@ def test_unsupported_cache_encoding_is_rejected_before_all...; symbols: _recipe, test_unsupported_cache_encoding_is_rejected_before_allocation, test_prefix_grain_cannot_flatten_strided_history_pages, test_prefix_grain_holds_whole_history_pages_without_flattening_them，涉及 `_recipe, test_unsupported_cache_encoding_is_rejected_before_allocation, test_prefix_grain_cannot_flatten_strided_history_pages`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +9/-4 (13 lines); hunks: -41,10 +41,19; -70,9 +79,6 @@ def groups(self) -> tuple[CacheGroupDeclaration, ...]:; symbols: Dots3NoteRecipe, prefix_granularity, layer_types, groups
  - `test/runtime/test_dots3_note_config.py` modified +5/-8 (13 lines); hunks: -142,7 +142,6 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):; -164,9 +163,10 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):; symbols: test_checkpoint_reaches_two_group_cache, test_mtp_uses_one_swa_layer_in_the_shared_cache
  - `test/runtime/test_dots3_note_cache.py` modified +6/-5 (11 lines); hunks: -83,7 +83,6 @@ def _recipe(*, draft_layers: int, pd: bool):; -224,11 +223,13 @@ def test_unsupported_cache_encoding_is_rejected_before_all...; symbols: _recipe, test_unsupported_cache_encoding_is_rejected_before_allocation, test_prefix_grain_cannot_flatten_strided_history_pages, test_prefix_grain_holds_whole_history_pages_without_flattening_them
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py
@@ -41,10 +41,19 @@
+# A multiple of both groups' spans (64-row DSA, 32-row SWA) that exceeds each:
+# a grain equal to a field's page size would request a flat, unstrided view.
+_DOTS3_NOTE_PREFIX_GRANULARITY = 128
+    @property
+    @override
+    def prefix_granularity(self) -> int:
diff -- test/runtime/test_dots3_note_config.py
@@ -142,7 +142,6 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):
-    assert args.prefix_granularity == 128
@@ -164,9 +163,10 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):
+    assert recipe.prefix_granularity == 128
-        prefix_granularity=config.prefix_granularity,
+        prefix_granularity=recipe.prefix_granularity,
@@ -207,7 +207,6 @@ def test_mtp_uses_one_swa_layer_in_the_shared_cache(checkpoint):
diff -- test/runtime/test_dots3_note_cache.py
@@ -83,7 +83,6 @@ def _recipe(*, draft_layers: int, pd: bool):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +9/-4
  - tests: `test/runtime/test_dots3_note_config.py` modified +5/-8; `test/runtime/test_dots3_note_cache.py` modified +6/-5
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_config.py`, `test/runtime/test_dots3_note_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2843 - cleanup(models): remove dead code from the model definitions

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2843
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/dots3_note.py`；关联提交 `ca8c78cf6bad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+10/-567，可读 patch 1218 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/dots3_note.py` modified +1/-1 (2 lines); hunks: -50,6 +50,7; -58,7 +59,6。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/dots3_note.py` modified +1/-1 (2 lines); hunks: -50,6 +50,7; -58,7 +59,6
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/dots3_note.py
@@ -50,6 +50,7 @@
+from tokenspeed.runtime.layers.utils import get_layer_id
@@ -58,7 +59,6 @@
-    get_layer_id,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/dots3_note.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3226 - refactor(models): build the DeepSeek-V3 decoder layer on BaseDecoderLayer

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3226
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/dots3_note.py`, `test/runtime/test_dots3_note_model.py`；关联提交 `9373c86b3225`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+186/-327，可读 patch 711 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/dots3_note.py` modified +26/-43 (69 lines); hunks: -32,7 +32,6; -56,9 +55,7; symbols: attention_cls, __init__, dense_batch_invariant, resolve_attn，涉及 `attention_cls, __init__, dense_batch_invariant`；`test/runtime/test_dots3_note_model.py` modified +1/-0 (1 lines); hunks: -366,6 +366,7 @@ def test_dense_and_moe_decoder_construct(layer_id, monkeypat...; symbols: test_dense_and_moe_decoder_construct，涉及 `test_dense_and_moe_decoder_construct`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/dots3_note.py` modified +26/-43 (69 lines); hunks: -32,7 +32,6; -56,9 +55,7; symbols: attention_cls, __init__, dense_batch_invariant, resolve_attn
  - `test/runtime/test_dots3_note_model.py` modified +1/-0 (1 lines); hunks: -366,6 +366,7 @@ def test_dense_and_moe_decoder_construct(layer_id, monkeypat...; symbols: test_dense_and_moe_decoder_construct
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/dots3_note.py
@@ -32,7 +32,6 @@
-from tokenspeed.runtime.distributed.comm_manager import CommManager
@@ -56,9 +55,7 @@
-    DeepseekV3MLP,
-    DeepseekV3MoE,
@@ -516,49 +513,35 @@ def attention_cls(self):
-        nn.Module.__init__(self)
diff -- test/runtime/test_dots3_note_model.py
@@ -366,6 +366,7 @@ def test_dense_and_moe_decoder_construct(layer_id, monkeypatch):
+        num_hidden_layers=2,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` modified +26/-43
  - tests: `test/runtime/test_dots3_note_model.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3098 - feat(lm-head): support tensor parallel heads across attention DP groups

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3098
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_dots3_note_nextn.py`；关联提交 `07f628c8d427`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+1121/-157，可读 patch 2146 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_dots3_note_nextn.py` modified +3/-1 (4 lines); hunks: -64,7 +64,9 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head，涉及 `test_draft_loader_preserves_own_embedding_and_shares_only_head`；`python/tokenspeed/runtime/layers/logits_processor.py` modified +265/-92 (357 lines); hunks: -328,15 +328,17 @@ def __init__(; -379,7 +381,26 @@ def __init__(; symbols: __init__, require_full_vocab_logits, sampled_vocab_shard, _init_all_gather_state，涉及 `__init__, require_full_vocab_logits, sampled_vocab_shard`；`python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +10/-7 (17 lines); hunks: -264,6 +264,7 @@ def __init__(; -395,13 +396,15 @@ def forward(; symbols: __init__, forward, checkpoint_weight_name_filter，涉及 `__init__, forward, checkpoint_weight_name_filter`；`python/tokenspeed/runtime/models/deepseek_nextn.py` modified +6/-4 (10 lines); hunks: -214,6 +214,7 @@ def __init__(; -232,10 +233,11 @@ def forward(; symbols: __init__, forward, get_hot_token_id，涉及 `__init__, forward, get_hot_token_id`。
- 代码 diff 细节:
  - `test/runtime/test_dots3_note_nextn.py` modified +3/-1 (4 lines); hunks: -64,7 +64,9 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head
  - `python/tokenspeed/runtime/layers/logits_processor.py` modified +265/-92 (357 lines); hunks: -328,15 +328,17 @@ def __init__(; -379,7 +381,26 @@ def __init__(; symbols: __init__, require_full_vocab_logits, sampled_vocab_shard, _init_all_gather_state
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +10/-7 (17 lines); hunks: -264,6 +264,7 @@ def __init__(; -395,13 +396,15 @@ def forward(; symbols: __init__, forward, checkpoint_weight_name_filter
  - `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +6/-4 (10 lines); hunks: -214,6 +214,7 @@ def __init__(; -232,10 +233,11 @@ def forward(; symbols: __init__, forward, get_hot_token_id
  - `python/tokenspeed/runtime/models/qwen3_5_nextn.py` modified +6/-4 (10 lines); hunks: -194,6 +194,7 @@ def __init__(; -263,10 +264,11 @@ def forward(; symbols: __init__, forward, checkpoint_weight_name_filter
- 关键代码摘录:

```diff
diff -- test/runtime/test_dots3_note_nextn.py
@@ -64,7 +64,9 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_head(monkeypatch):
-    layout = SimpleNamespace(tp_group=None, tp_size=1, dp_lm_head_tp=False)
+    layout = SimpleNamespace(
+        tp_group=None, tp_size=1, attn_tp_size=1, dp_lm_head_tp=False
+    )
diff -- python/tokenspeed/runtime/layers/logits_processor.py
@@ -328,15 +328,17 @@ def __init__(
+        attn_tp_size: int,
-        data-parallel for attention and hold different rows: the rows are
-        all-gathered before the logits GEMM and the vocab shards transposed
-        back to each rank's own rows afterwards (``skip_all_gather`` is then
-        required, as the plain vocab all-gather does not apply). ``False`` is
-        today's layout: every rank of the group holds the same rows.
diff -- python/tokenspeed/runtime/models/qwen4_exp_nextn.py
@@ -264,6 +264,7 @@ def __init__(
+            attn_tp_size=mapping.attn.tp_size,
@@ -395,13 +396,15 @@ def forward(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_dots3_note_nextn.py` modified +3/-1
  - runtime: `python/tokenspeed/runtime/layers/logits_processor.py` modified +265/-92; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +10/-7; `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +6/-4; `python/tokenspeed/runtime/models/qwen3_5_nextn.py` modified +6/-4; `python/tokenspeed/runtime/models/base/causal_lm.py` modified +1/-0; `python/tokenspeed/runtime/models/beam.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_nextn.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3082 - feat(k3.1): support KV/context parallelism on gfx950 and serve startup requests

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3082
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py`, `test/runtime/test_dots3_note_cache.py`；关联提交 `9159a6443d84`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 120 个文件，+10011/-878，可读 patch 14999 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +5/-0 (5 lines); hunks: -90,7 +90,11 @@ def _init_prefill_metadata(; -116,6 +120,7 @@ def _init_prefill_metadata(; symbols: _init_prefill_metadata，涉及 `_init_prefill_metadata`；`test/runtime/test_dots3_note_cache.py` modified +3/-2 (5 lines); hunks: -522,7 +522,7 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):; -552,6 +552,7 @@ def test_swa_leaf_cold_prefill_masks_the_left_boundary(swa_l...; symbols: test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize，涉及 `test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +5/-0 (5 lines); hunks: -90,7 +90,11 @@ def _init_prefill_metadata(; -116,6 +120,7 @@ def _init_prefill_metadata(; symbols: _init_prefill_metadata
  - `test/runtime/test_dots3_note_cache.py` modified +3/-2 (5 lines); hunks: -522,7 +522,7 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):; -552,6 +552,7 @@ def test_swa_leaf_cold_prefill_masks_the_left_boundary(swa_l...; symbols: test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/dots3_note.py
@@ -90,7 +90,11 @@ def _init_prefill_metadata(
+        page_table_cpu,
+        # The window's shifted prefix table has no host copy; a sharded cache
+        # would need one and refuses None.
+        del page_table_cpu
@@ -116,6 +120,7 @@ def _init_prefill_metadata(
+            page_table_cpu=None,
diff -- test/runtime/test_dots3_note_cache.py
@@ -522,7 +522,7 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):
-        prefix + extend, prefix, prefix_cpu, extend, extend_cpu, table
+        prefix + extend, prefix, prefix_cpu, extend, extend_cpu, table, None
@@ -552,6 +552,7 @@ def test_swa_leaf_cold_prefill_masks_the_left_boundary(swa_leaf):
+        None,
@@ -621,7 +622,7 @@ def initialize(prefix_lengths):
-            prefix + extend, prefix, prefix_cpu, extend, extend_cpu, table
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +5/-0
  - tests: `test/runtime/test_dots3_note_cache.py` modified +3/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3452 - build(deps): upgrade tokenspeed-deepgemm to 2.8.2

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3452
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py`；关联提交 `87136a24f95f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+714/-321，可读 patch 2339 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` modified +2/-4 (6 lines); hunks: -24,8 +24,8; -98,11 +98,9 @@ def set_index_k_buffer(; symbols: set_index_k_buffer，涉及 `set_index_k_buffer`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` modified +2/-4 (6 lines); hunks: -24,8 +24,8; -98,11 +98,9 @@ def set_index_k_buffer(; symbols: set_index_k_buffer
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py
@@ -24,8 +24,8 @@
+    quantize_index_k_rows,
-from tokenspeed_kernel.ops.quantization import quantize_fp8
@@ -98,11 +98,9 @@ def set_index_k_buffer(
-        keys, scales = quantize_fp8(
+        keys, scales = quantize_index_k_rows(
-            granularity="token_group",
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3362 - feat(pd): decode-extra-slots

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3362
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_dots3_note_cache.py`；关联提交 `34eaef6da1e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 181 个文件，+2329/-170，可读 patch 5368 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_dots3_note_cache.py` modified +5/-1 (6 lines); hunks: -85,6 +85,7 @@ def _recipe(*, draft_layers: int, pd: bool):; -392,6 +393,7 @@ def test_scheduler_reuses_both_history_groups():; symbols: _recipe, test_scheduler_reuses_both_history_groups, dots_runtime，涉及 `_recipe, test_scheduler_reuses_both_history_groups, dots_runtime`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7 (24 lines); hunks: -178,8 +178,12 @@ def setup_for_layers(; -497,13 +501,19 @@ def scheduler_limits(self) -> SchedulerLimits:; symbols: setup_for_layers, scheduler_limits，涉及 `setup_for_layers, scheduler_limits`；`python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2 (16 lines); hunks: -204,6 +204,8 @@ class AttnConfig:; -235,6 +237,13 @@ class AttnConfig:; symbols: AttnConfig, __post_init__, model_wide_kwargs，涉及 `AttnConfig, __post_init__, model_wide_kwargs`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3 (8 lines); hunks: -431,9 +431,11 @@ def workspace_bytes(self) -> int:; -444,7 +446,7 @@ def pool_options(self) -> Glm53FlashPoolOptions:; symbols: workspace_bytes, pool_options，涉及 `workspace_bytes, pool_options`。
- 代码 diff 细节:
  - `test/runtime/test_dots3_note_cache.py` modified +5/-1 (6 lines); hunks: -85,6 +85,7 @@ def _recipe(*, draft_layers: int, pd: bool):; -392,6 +393,7 @@ def test_scheduler_reuses_both_history_groups():; symbols: _recipe, test_scheduler_reuses_both_history_groups, dots_runtime
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7 (24 lines); hunks: -178,8 +178,12 @@ def setup_for_layers(; -497,13 +501,19 @@ def scheduler_limits(self) -> SchedulerLimits:; symbols: setup_for_layers, scheduler_limits
  - `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2 (16 lines); hunks: -204,6 +204,8 @@ class AttnConfig:; -235,6 +237,13 @@ class AttnConfig:; symbols: AttnConfig, __post_init__, model_wide_kwargs
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3 (8 lines); hunks: -431,9 +431,11 @@ def workspace_bytes(self) -> int:; -444,7 +446,7 @@ def pool_options(self) -> Glm53FlashPoolOptions:; symbols: workspace_bytes, pool_options
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +4/-2 (6 lines); hunks: -145,7 +145,8 @@ class SchedulerLimits:; -177,7 +178,8 @@ def capacity_model(; symbols: SchedulerLimits, capacity_model
- 关键代码摘录:

```diff
diff -- test/runtime/test_dots3_note_cache.py
@@ -85,6 +85,7 @@ def _recipe(*, draft_layers: int, pd: bool):
+        max_resident_requests=2,
@@ -392,6 +393,7 @@ def test_scheduler_reuses_both_history_groups():
+    config.max_resident_requests = 2
@@ -493,7 +495,9 @@ def dots_runtime(monkeypatch):
-    recipe.attn_config = replace(recipe.attn_config, device="cuda", max_bs=3)
+    recipe.attn_config = replace(
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py
@@ -178,8 +178,12 @@ def setup_for_layers(
-                request_slots=RequestSlotLayout(self.attn_config.max_bs).capacity,
-                device_rows=RequestSlotLayout(self.attn_config.max_bs).capacity
+                request_slots=RequestSlotLayout(
+                    self.attn_config.max_resident_requests
+                ).capacity,
+                device_rows=RequestSlotLayout(
diff -- python/tokenspeed/runtime/layers/attention/configs/base.py
@@ -204,6 +204,8 @@ class AttnConfig:
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_dots3_note_cache.py` modified +5/-1
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7; `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +4/-2; `python/tokenspeed/runtime/layers/attention/backends/specific/inkling.py` modified +2/-2; `python/tokenspeed/runtime/execution/model_executor.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3511 - build: serve the scheduler Python API from tokenspeed-engine

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3511
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_dots3_note_cache.py`；关联提交 `cf1e2923f79d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 62 个文件，+276/-230，可读 patch 1246 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_dots3_note_cache.py` modified +1/-1 (2 lines); hunks: -373,7 +373,7 @@ def test_router_rejects_a_global_page_override():; symbols: test_router_rejects_a_global_page_override, test_scheduler_reuses_both_history_groups，涉及 `test_router_rejects_a_global_page_override, test_scheduler_reuses_both_history_groups`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7；`tokenspeed-engine/python/tokenspeed_engine/scheduler.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _forward_batch_repr，涉及 `_forward_batch_repr`；`tokenspeed-engine/README.md` modified +4/-3 (7 lines); hunks: -95,9 +95,10 @@ repository root. It builds both native extensions and the sch...。
- 代码 diff 细节:
  - `test/runtime/test_dots3_note_cache.py` modified +1/-1 (2 lines); hunks: -373,7 +373,7 @@ def test_router_rejects_a_global_page_override():; symbols: test_router_rejects_a_global_page_override, test_scheduler_reuses_both_history_groups
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7
  - `tokenspeed-engine/python/tokenspeed_engine/scheduler.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _forward_batch_repr
  - `tokenspeed-engine/README.md` modified +4/-3 (7 lines); hunks: -95,9 +95,10 @@ repository root. It builds both native extensions and the sch...
  - `python/tokenspeed/runtime/cache/l3/config.py` modified +2/-2 (4 lines); hunks: -30,7 +30,7; -53,7 +53,7 @@ class StorageRuntimeConfig:; symbols: StorageRuntimeConfig, from_extra_config
- 关键代码摘录:

```diff
diff -- test/runtime/test_dots3_note_cache.py
@@ -373,7 +373,7 @@ def test_router_rejects_a_global_page_override():
-    import tokenspeed_scheduler as ts
+    import tokenspeed_engine.scheduler as ts
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py
@@ -34,7 +34,7 @@
-from tokenspeed_scheduler import (
+from tokenspeed_engine.scheduler import (
diff -- tokenspeed-engine/python/tokenspeed_engine/scheduler.py
@@ -0,0 +1,112 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-engine/README.md
@@ -95,9 +95,10 @@ repository root. It builds both native extensions and the scheduler together.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_dots3_note_cache.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +1/-1; `tokenspeed-engine/python/tokenspeed_engine/scheduler.py` added +112/-0; `tokenspeed-engine/README.md` modified +4/-3; `python/tokenspeed/runtime/cache/l3/config.py` modified +2/-2; `python/tokenspeed/runtime/cache/l2/executor.py` modified +1/-1; `python/tokenspeed/runtime/engine/rank_setup.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3614 - refactor(attention): pass extend_with_prefix to the MLA prefill hook

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3614
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py`, `test/runtime/test_dots3_note_cache.py`；关联提交 `1df4f4ba287d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+58/-12，可读 patch 204 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +3/-0 (3 lines); hunks: -91,6 +91,8 @@ def _init_prefill_metadata(; -121,6 +123,7 @@ def _init_prefill_metadata(; symbols: _init_prefill_metadata，涉及 `_init_prefill_metadata`；`test/runtime/test_dots3_note_cache.py` modified +17/-2 (19 lines); hunks: -526,7 +526,14 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):; -557,6 +564,7 @@ def test_swa_leaf_cold_prefill_masks_the_left_boundary(swa_l...; symbols: test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize，涉及 `test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +3/-0 (3 lines); hunks: -91,6 +91,8 @@ def _init_prefill_metadata(; -121,6 +123,7 @@ def _init_prefill_metadata(; symbols: _init_prefill_metadata
  - `test/runtime/test_dots3_note_cache.py` modified +17/-2 (19 lines); hunks: -526,7 +526,14 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):; -557,6 +564,7 @@ def test_swa_leaf_cold_prefill_masks_the_left_boundary(swa_l...; symbols: test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/dots3_note.py
@@ -91,6 +91,8 @@ def _init_prefill_metadata(
+        *,
+        extend_with_prefix,
@@ -121,6 +123,7 @@ def _init_prefill_metadata(
+            extend_with_prefix=extend_with_prefix,
diff -- test/runtime/test_dots3_note_cache.py
@@ -526,7 +526,14 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):
-        prefix + extend, prefix, prefix_cpu, extend, extend_cpu, table, None
+        prefix + extend,
+        prefix,
+        prefix_cpu,
+        extend,
+        extend_cpu,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +3/-0
  - tests: `test/runtime/test_dots3_note_cache.py` modified +17/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4014 - feat(dsa): support BF16 indexer logits

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4014
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/dots3_note.py`, `test/runtime/test_dots3_note_cache.py`；关联提交 `8f57dcaa5818`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 62 个文件，+951/-137，可读 patch 3497 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/dots3_note.py` modified +2/-0 (2 lines); hunks: -358,6 +358,7 @@ def _dsa_prefill(self, query, index_q, weights, ctx, leaf):; -391,6 +392,7 @@ def _dsa_decode_topk(self, index_q, weights, ctx, leaf):; symbols: _dsa_prefill, _dsa_decode_topk，涉及 `_dsa_prefill, _dsa_decode_topk`；`test/runtime/test_dots3_note_cache.py` modified +1/-0 (1 lines); hunks: -76,6 +76,7 @@ def _recipe(*, draft_layers: int, pd: bool):; symbols: _recipe，涉及 `_recipe`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/dots3_note.py` modified +2/-0 (2 lines); hunks: -358,6 +358,7 @@ def _dsa_prefill(self, query, index_q, weights, ctx, leaf):; -391,6 +392,7 @@ def _dsa_decode_topk(self, index_q, weights, ctx, leaf):; symbols: _dsa_prefill, _dsa_decode_topk
  - `test/runtime/test_dots3_note_cache.py` modified +1/-0 (1 lines); hunks: -76,6 +76,7 @@ def _recipe(*, draft_layers: int, pd: bool):; symbols: _recipe
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/dots3_note.py
@@ -358,6 +358,7 @@ def _dsa_prefill(self, query, index_q, weights, ctx, leaf):
+            logits_dtype=leaf.indexer_logits_dtype,
@@ -391,6 +392,7 @@ def _dsa_decode_topk(self, index_q, weights, ctx, leaf):
+            logits_dtype=leaf.indexer_logits_dtype,
diff -- test/runtime/test_dots3_note_cache.py
@@ -76,6 +76,7 @@ def _recipe(*, draft_layers: int, pd: bool):
+        indexer_logits_dtype=torch.float32,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` modified +2/-0
  - tests: `test/runtime/test_dots3_note_cache.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4158 - feat(moe): fuse the router and the shared expert into MoEBlock

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4158
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/dots3_note.py`；关联提交 `add736c8c0ea`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+541/-19，可读 patch 712 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/dots3_note.py` modified +3/-0 (3 lines); hunks: -542,6 +542,9 @@ def resolve_mlp(self, prefix: str) -> nn.Module:; symbols: resolve_mlp，涉及 `resolve_mlp`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/dots3_note.py` modified +3/-0 (3 lines); hunks: -542,6 +542,9 @@ def resolve_mlp(self, prefix: str) -> nn.Module:; symbols: resolve_mlp
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/dots3_note.py
@@ -542,6 +542,9 @@ def resolve_mlp(self, prefix: str) -> nn.Module:
+            # The fused router kernel rounds logits to the weight dtype;
+            # this router keeps them in FP32.
+            mlp.router_topk_fused = False
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/dots3_note.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4259 - perf(glm5): faster MTP draft step; fix the NextN draft embedding under TP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4259
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_dots3_note_nextn.py`；关联提交 `07980bc6935a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+688/-41，可读 patch 956 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_dots3_note_nextn.py` modified +6/-1 (7 lines); hunks: -28,6 +28,7; -38,7 +39,11 @@ def test_draft_loader_preserves_own_embedding_and_shares_only...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head，涉及 `test_draft_loader_preserves_own_embedding_and_shares_only_head`；`python/tokenspeed/runtime/models/deepseek_nextn.py` modified +53/-15 (68 lines); hunks: -26,6 +26,7; -35,7 +36,7; symbols: __init__, forward, eh_proj_input, DeepseekNextNWeights，涉及 `__init__, forward, eh_proj_input`；`python/tokenspeed/runtime/layers/vocab_parallel_embedding.py` modified +25/-0 (25 lines); hunks: -469,6 +469,31 @@ def weight_loader(self, param: Parameter, loaded_weight: to...; symbols: weight_loader, alias_weight, _fused_shard_gather，涉及 `weight_loader, alias_weight, _fused_shard_gather`；`python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +10/-12 (22 lines); hunks: -70,22 +70,20 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `test/runtime/test_dots3_note_nextn.py` modified +6/-1 (7 lines); hunks: -28,6 +28,7; -38,7 +39,11 @@ def test_draft_loader_preserves_own_embedding_and_shares_only...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head
  - `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +53/-15 (68 lines); hunks: -26,6 +26,7; -35,7 +36,7; symbols: __init__, forward, eh_proj_input, DeepseekNextNWeights
  - `python/tokenspeed/runtime/layers/vocab_parallel_embedding.py` modified +25/-0 (25 lines); hunks: -469,6 +469,31 @@ def weight_loader(self, param: Parameter, loaded_weight: to...; symbols: weight_loader, alias_weight, _fused_shard_gather
  - `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +10/-12 (22 lines); hunks: -70,22 +70,20 @@ def forward(; symbols: forward
  - `python/tokenspeed/runtime/models/deepseek_v3.py` modified +0/-8 (8 lines); hunks: -2293,14 +2293,6 @@ def post_load_weights(self):; symbols: post_load_weights, get_embed_and_head, set_embed_and_head, get_model_config_for_expert_location
- 关键代码摘录:

```diff
diff -- test/runtime/test_dots3_note_nextn.py
@@ -28,6 +28,7 @@
+from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
@@ -38,7 +39,11 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_head(monkeypatch):
-    draft.model.embed_tokens = nn.Embedding(8, 4)
+    # The draft's real embedding class, whose table set_embed_and_head
+    # aliases (alias_weight) only when it holds the same vocab partition.
+    draft.model.embed_tokens = VocabParallelEmbedding(
diff -- python/tokenspeed/runtime/models/deepseek_nextn.py
@@ -26,6 +26,7 @@
+from tokenspeed_kernel.ops.layernorm import nextn_input_rmsnorm
@@ -35,7 +36,7 @@
-from tokenspeed.runtime.layers.linear import ReplicatedLinear
+from tokenspeed.runtime.layers.linear import ReplicatedLinear, RowParallelLinear
@@ -111,18 +112,33 @@ def __init__(
+        # The draft aliases the target's embedding table (set_embed_and_head),
diff -- python/tokenspeed/runtime/layers/vocab_parallel_embedding.py
@@ -469,6 +469,31 @@ def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_dots3_note_nextn.py` modified +6/-1
  - runtime: `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +53/-15; `python/tokenspeed/runtime/layers/vocab_parallel_embedding.py` modified +25/-0; `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +10/-12; `python/tokenspeed/runtime/models/deepseek_v3.py` modified +0/-8; `python/tokenspeed/runtime/models/base/causal_lm.py` modified +1/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/triton.py` modified +176/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_dots3_note_nextn.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
