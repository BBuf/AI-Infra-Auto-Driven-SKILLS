# TokenSpeed dots3 (dots.note) Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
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

## PR Coverage Summary

- Git timeline checked through [43493ad44cd7](https://github.com/lightseekorg/tokenspeed/commit/43493ad44cd7ae7246d04e2bff9548f9c23250df) on 2026-12-07
- Git-traced PRs: 16
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 16
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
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

## Per-PR Diff Audit Cards

### PR #2141 - feat(model): support dots3-note-prev

- Link: https://github.com/lightseekorg/tokenspeed/pull/2141
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/dots3_note_config.py`, `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py`, `python/tokenspeed/runtime/layers/attention/configs/dots3_note.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` and 11 files; associated commits `14703c0756b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +3847/-50, 4459 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/dots3_note.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: Dots3NoteIndexer, __init__, forward, Dots3NoteAttention, touching `Dots3NoteIndexer, __init__, forward`; `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` added +237/-0 (237 lines); hunks: -0,0 +1,237; symbols: Dots3NoteCacheGroupRouter, register_step_counter, Dots3NoteDSABackend, _make_dense_leaf, touching `Dots3NoteCacheGroupRouter, register_step_counter, Dots3NoteDSABackend`; `python/tokenspeed/runtime/models/dots3_note_nextn.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: Dots3NoteDraftAttention, forward, Dots3NoteDraftDecoderLayer, attention_cls, touching `Dots3NoteDraftAttention, forward, Dots3NoteDraftDecoderLayer`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` added +166/-0 (166 lines); hunks: -0,0 +1,166; symbols: Dots3NoteRecipe, layer_types, max_padding_fraction, groups, touching `Dots3NoteRecipe, layer_types, max_padding_fraction`.
- Code diff details:
  - `python/tokenspeed/runtime/models/dots3_note.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: Dots3NoteIndexer, __init__, forward, Dots3NoteAttention
  - `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` added +237/-0 (237 lines); hunks: -0,0 +1,237; symbols: Dots3NoteCacheGroupRouter, register_step_counter, Dots3NoteDSABackend, _make_dense_leaf
  - `python/tokenspeed/runtime/models/dots3_note_nextn.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: Dots3NoteDraftAttention, forward, Dots3NoteDraftDecoderLayer, attention_cls
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` added +166/-0 (166 lines); hunks: -0,0 +1,166; symbols: Dots3NoteRecipe, layer_types, max_padding_fraction, groups
  - `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: Dots3NoteTokenToKVPool, get_kv_size_bytes, get_value_buffer, set_kv_buffer
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` added +668/-0; `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` added +237/-0; `python/tokenspeed/runtime/models/dots3_note_nextn.py` added +198/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` added +166/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` added +116/-0; `python/tokenspeed/runtime/layers/attention/configs/dots3_note.py` added +89/-0
  - tests: `test/runtime/test_dots3_note_cache.py` added +704/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2486 - fix(spec): refuse to alias a quantized target LM head's weight into a draft

- Link: https://github.com/lightseekorg/tokenspeed/pull/2486
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_dots3_note_nextn.py`; associated commits `77bcac5f6e61`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +76/-4, 154 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_dots3_note_nextn.py` modified +1/-1 (2 lines); hunks: -69,7 +69,7 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head, touching `test_draft_loader_preserves_own_embedding_and_shares_only_head`; `python/tokenspeed/runtime/execution/factory.py` modified +23/-0 (23 lines); hunks: -33,6 +33,9; -109,10 +112,30 @@ def _share_target_embed_and_head(model_runner: ModelRunner...; symbols: _share_target_embed_and_head, _refuse_aliased_quantized_head, _require_draft_embedding, touching `_share_target_embed_and_head, _refuse_aliased_quantized_head, _require_draft_embedding`.
- Code diff details:
  - `test/runtime/test_dots3_note_nextn.py` modified +1/-1 (2 lines); hunks: -69,7 +69,7 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head
  - `python/tokenspeed/runtime/execution/factory.py` modified +23/-0 (23 lines); hunks: -33,6 +33,9; -109,10 +112,30 @@ def _share_target_embed_and_head(model_runner: ModelRunner...; symbols: _share_target_embed_and_head, _refuse_aliased_quantized_head, _require_draft_embedding
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_dots3_note_nextn.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/execution/factory.py` modified +23/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_nextn.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2603 - feat(engine): run every engine rank on the Rust control plane (RFC 0002)

- Link: https://github.com/lightseekorg/tokenspeed/pull/2603
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_dots3_note_cache.py`; associated commits `eb67f442377e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 400 files, +37838/-37392, 79146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_dots3_note_cache.py` modified +6/-4 (10 lines); hunks: -178,15 +178,17 @@ def test_history_and_draft_fields_share_the_planned_arena(; symbols: test_history_and_draft_fields_share_the_planned_arena, touching `test_history_and_draft_fields_share_the_planned_arena`; `python/tokenspeed/runtime/entrypoints/engine.py` modified +312/-121 (433 lines); hunks: -39,11 +39,13; -56,21 +58,20 @@ def _ignore_threading_atexit(*args, **kwargs) -> None:; symbols: _ignore_threading_atexit, __init__, shutdown, touching `_ignore_threading_atexit, __init__, shutdown`; `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7; `python/tokenspeed/runtime/execution/model_executor.py` modified +0/-0 (0 lines).
- Code diff details:
  - `test/runtime/test_dots3_note_cache.py` modified +6/-4 (10 lines); hunks: -178,15 +178,17 @@ def test_history_and_draft_fields_share_the_planned_arena(; symbols: test_history_and_draft_fields_share_the_planned_arena
  - `python/tokenspeed/runtime/entrypoints/engine.py` modified +312/-121 (433 lines); hunks: -39,11 +39,13; -56,21 +58,20 @@ def _ignore_threading_atexit(*args, **kwargs) -> None:; symbols: _ignore_threading_atexit, __init__, shutdown
  - `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +0/-0 (0 lines)
  - `python/tokenspeed/runtime/layers/logits_processor.py` modified +0/-0 (0 lines)
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_dots3_note_cache.py` modified +6/-4
  - runtime: `python/tokenspeed/runtime/entrypoints/engine.py` modified +312/-121; `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +1/-1; `python/tokenspeed/runtime/execution/model_executor.py` modified +0/-0; `python/tokenspeed/runtime/layers/logits_processor.py` modified +0/-0; `python/tokenspeed/runtime/multimodal/inputs.py` modified +0/-0; `tokenspeed-engine/crates/ts-wire/src/multimodal.rs` added +0/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2741 - fix(cache): resolve the PP and QCP KV cache logical-capacity issue

- Link: https://github.com/lightseekorg/tokenspeed/pull/2741
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py`; associated commits `92bc207202ca`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +596/-141, 963 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +2/-5 (7 lines); hunks: -147,11 +147,8 @@ def packing(self, groups: Sequence[CacheGroupDeclaration])...; symbols: packing, num_lcm_blocks, select_num_lcm_blocks, token_capacity, touching `packing, num_lcm_blocks, select_num_lcm_blocks`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +2/-5 (7 lines); hunks: -147,11 +147,8 @@ def packing(self, groups: Sequence[CacheGroupDeclaration])...; symbols: packing, num_lcm_blocks, select_num_lcm_blocks, token_capacity
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +2/-5
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2830 - refactor(cache): let each cache recipe declare its prefix granularity

- Link: https://github.com/lightseekorg/tokenspeed/pull/2830
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py`, `test/runtime/test_dots3_note_cache.py`, `test/runtime/test_dots3_note_config.py`; associated commits `73ab3056b98c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 81 files, +349/-369, 2044 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +9/-4 (13 lines); hunks: -41,10 +41,19; -70,9 +79,6 @@ def groups(self) -> tuple[CacheGroupDeclaration, ...]:; symbols: Dots3NoteRecipe, prefix_granularity, layer_types, groups, touching `Dots3NoteRecipe, prefix_granularity, layer_types`; `test/runtime/test_dots3_note_config.py` modified +5/-8 (13 lines); hunks: -142,7 +142,6 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):; -164,9 +163,10 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):; symbols: test_checkpoint_reaches_two_group_cache, test_mtp_uses_one_swa_layer_in_the_shared_cache, touching `test_checkpoint_reaches_two_group_cache, test_mtp_uses_one_swa_layer_in_the_shared_cache`; `test/runtime/test_dots3_note_cache.py` modified +6/-5 (11 lines); hunks: -83,7 +83,6 @@ def _recipe(*, draft_layers: int, pd: bool):; -224,11 +223,13 @@ def test_unsupported_cache_encoding_is_rejected_before_all...; symbols: _recipe, test_unsupported_cache_encoding_is_rejected_before_allocation, test_prefix_grain_cannot_flatten_strided_history_pages, test_prefix_grain_holds_whole_history_pages_without_flattening_them, touching `_recipe, test_unsupported_cache_encoding_is_rejected_before_allocation, test_prefix_grain_cannot_flatten_strided_history_pages`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +9/-4 (13 lines); hunks: -41,10 +41,19; -70,9 +79,6 @@ def groups(self) -> tuple[CacheGroupDeclaration, ...]:; symbols: Dots3NoteRecipe, prefix_granularity, layer_types, groups
  - `test/runtime/test_dots3_note_config.py` modified +5/-8 (13 lines); hunks: -142,7 +142,6 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):; -164,9 +163,10 @@ def test_checkpoint_reaches_two_group_cache(checkpoint):; symbols: test_checkpoint_reaches_two_group_cache, test_mtp_uses_one_swa_layer_in_the_shared_cache
  - `test/runtime/test_dots3_note_cache.py` modified +6/-5 (11 lines); hunks: -83,7 +83,6 @@ def _recipe(*, draft_layers: int, pd: bool):; -224,11 +223,13 @@ def test_unsupported_cache_encoding_is_rejected_before_all...; symbols: _recipe, test_unsupported_cache_encoding_is_rejected_before_allocation, test_prefix_grain_cannot_flatten_strided_history_pages, test_prefix_grain_holds_whole_history_pages_without_flattening_them
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/dots3_note.py` modified +9/-4
  - tests: `test/runtime/test_dots3_note_config.py` modified +5/-8; `test/runtime/test_dots3_note_cache.py` modified +6/-5
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_config.py`, `test/runtime/test_dots3_note_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2843 - cleanup(models): remove dead code from the model definitions

- Link: https://github.com/lightseekorg/tokenspeed/pull/2843
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/dots3_note.py`; associated commits `ca8c78cf6bad`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +10/-567, 1218 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/dots3_note.py` modified +1/-1 (2 lines); hunks: -50,6 +50,7; -58,7 +59,6.
- Code diff details:
  - `python/tokenspeed/runtime/models/dots3_note.py` modified +1/-1 (2 lines); hunks: -50,6 +50,7; -58,7 +59,6
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/dots3_note.py
@@ -50,6 +50,7 @@
+from tokenspeed.runtime.layers.utils import get_layer_id
@@ -58,7 +59,6 @@
-    get_layer_id,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/dots3_note.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3226 - refactor(models): build the DeepSeek-V3 decoder layer on BaseDecoderLayer

- Link: https://github.com/lightseekorg/tokenspeed/pull/3226
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/dots3_note.py`, `test/runtime/test_dots3_note_model.py`; associated commits `9373c86b3225`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +186/-327, 711 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/dots3_note.py` modified +26/-43 (69 lines); hunks: -32,7 +32,6; -56,9 +55,7; symbols: attention_cls, __init__, dense_batch_invariant, resolve_attn, touching `attention_cls, __init__, dense_batch_invariant`; `test/runtime/test_dots3_note_model.py` modified +1/-0 (1 lines); hunks: -366,6 +366,7 @@ def test_dense_and_moe_decoder_construct(layer_id, monkeypat...; symbols: test_dense_and_moe_decoder_construct, touching `test_dense_and_moe_decoder_construct`.
- Code diff details:
  - `python/tokenspeed/runtime/models/dots3_note.py` modified +26/-43 (69 lines); hunks: -32,7 +32,6; -56,9 +55,7; symbols: attention_cls, __init__, dense_batch_invariant, resolve_attn
  - `test/runtime/test_dots3_note_model.py` modified +1/-0 (1 lines); hunks: -366,6 +366,7 @@ def test_dense_and_moe_decoder_construct(layer_id, monkeypat...; symbols: test_dense_and_moe_decoder_construct
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` modified +26/-43
  - tests: `test/runtime/test_dots3_note_model.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3098 - feat(lm-head): support tensor parallel heads across attention DP groups

- Link: https://github.com/lightseekorg/tokenspeed/pull/3098
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_dots3_note_nextn.py`; associated commits `07f628c8d427`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +1121/-157, 2146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_dots3_note_nextn.py` modified +3/-1 (4 lines); hunks: -64,7 +64,9 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head, touching `test_draft_loader_preserves_own_embedding_and_shares_only_head`; `python/tokenspeed/runtime/layers/logits_processor.py` modified +265/-92 (357 lines); hunks: -328,15 +328,17 @@ def __init__(; -379,7 +381,26 @@ def __init__(; symbols: __init__, require_full_vocab_logits, sampled_vocab_shard, _init_all_gather_state, touching `__init__, require_full_vocab_logits, sampled_vocab_shard`; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +10/-7 (17 lines); hunks: -264,6 +264,7 @@ def __init__(; -395,13 +396,15 @@ def forward(; symbols: __init__, forward, checkpoint_weight_name_filter, touching `__init__, forward, checkpoint_weight_name_filter`; `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +6/-4 (10 lines); hunks: -214,6 +214,7 @@ def __init__(; -232,10 +233,11 @@ def forward(; symbols: __init__, forward, get_hot_token_id, touching `__init__, forward, get_hot_token_id`.
- Code diff details:
  - `test/runtime/test_dots3_note_nextn.py` modified +3/-1 (4 lines); hunks: -64,7 +64,9 @@ def test_draft_loader_preserves_own_embedding_and_shares_only_...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head
  - `python/tokenspeed/runtime/layers/logits_processor.py` modified +265/-92 (357 lines); hunks: -328,15 +328,17 @@ def __init__(; -379,7 +381,26 @@ def __init__(; symbols: __init__, require_full_vocab_logits, sampled_vocab_shard, _init_all_gather_state
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +10/-7 (17 lines); hunks: -264,6 +264,7 @@ def __init__(; -395,13 +396,15 @@ def forward(; symbols: __init__, forward, checkpoint_weight_name_filter
  - `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +6/-4 (10 lines); hunks: -214,6 +214,7 @@ def __init__(; -232,10 +233,11 @@ def forward(; symbols: __init__, forward, get_hot_token_id
  - `python/tokenspeed/runtime/models/qwen3_5_nextn.py` modified +6/-4 (10 lines); hunks: -194,6 +194,7 @@ def __init__(; -263,10 +264,11 @@ def forward(; symbols: __init__, forward, checkpoint_weight_name_filter
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_dots3_note_nextn.py` modified +3/-1
  - runtime: `python/tokenspeed/runtime/layers/logits_processor.py` modified +265/-92; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +10/-7; `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +6/-4; `python/tokenspeed/runtime/models/qwen3_5_nextn.py` modified +6/-4; `python/tokenspeed/runtime/models/base/causal_lm.py` modified +1/-0; `python/tokenspeed/runtime/models/beam.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_nextn.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3082 - feat(k3.1): support KV/context parallelism on gfx950 and serve startup requests

- Link: https://github.com/lightseekorg/tokenspeed/pull/3082
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py`, `test/runtime/test_dots3_note_cache.py`; associated commits `9159a6443d84`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 120 files, +10011/-878, 14999 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +5/-0 (5 lines); hunks: -90,7 +90,11 @@ def _init_prefill_metadata(; -116,6 +120,7 @@ def _init_prefill_metadata(; symbols: _init_prefill_metadata, touching `_init_prefill_metadata`; `test/runtime/test_dots3_note_cache.py` modified +3/-2 (5 lines); hunks: -522,7 +522,7 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):; -552,6 +552,7 @@ def test_swa_leaf_cold_prefill_masks_the_left_boundary(swa_l...; symbols: test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize, touching `test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +5/-0 (5 lines); hunks: -90,7 +90,11 @@ def _init_prefill_metadata(; -116,6 +120,7 @@ def _init_prefill_metadata(; symbols: _init_prefill_metadata
  - `test/runtime/test_dots3_note_cache.py` modified +3/-2 (5 lines); hunks: -522,7 +522,7 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):; -552,6 +552,7 @@ def test_swa_leaf_cold_prefill_masks_the_left_boundary(swa_l...; symbols: test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +5/-0
  - tests: `test/runtime/test_dots3_note_cache.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3452 - build(deps): upgrade tokenspeed-deepgemm to 2.8.2

- Link: https://github.com/lightseekorg/tokenspeed/pull/3452
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py`; associated commits `87136a24f95f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +714/-321, 2339 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` modified +2/-4 (6 lines); hunks: -24,8 +24,8; -98,11 +98,9 @@ def set_index_k_buffer(; symbols: set_index_k_buffer, touching `set_index_k_buffer`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` modified +2/-4 (6 lines); hunks: -24,8 +24,8; -98,11 +98,9 @@ def set_index_k_buffer(; symbols: set_index_k_buffer
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py` modified +2/-4
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/layers/attention/kv_cache/dots3_note.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3362 - feat(pd): decode-extra-slots

- Link: https://github.com/lightseekorg/tokenspeed/pull/3362
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_dots3_note_cache.py`; associated commits `34eaef6da1e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 181 files, +2329/-170, 5368 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_dots3_note_cache.py` modified +5/-1 (6 lines); hunks: -85,6 +85,7 @@ def _recipe(*, draft_layers: int, pd: bool):; -392,6 +393,7 @@ def test_scheduler_reuses_both_history_groups():; symbols: _recipe, test_scheduler_reuses_both_history_groups, dots_runtime, touching `_recipe, test_scheduler_reuses_both_history_groups, dots_runtime`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7 (24 lines); hunks: -178,8 +178,12 @@ def setup_for_layers(; -497,13 +501,19 @@ def scheduler_limits(self) -> SchedulerLimits:; symbols: setup_for_layers, scheduler_limits, touching `setup_for_layers, scheduler_limits`; `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2 (16 lines); hunks: -204,6 +204,8 @@ class AttnConfig:; -235,6 +237,13 @@ class AttnConfig:; symbols: AttnConfig, __post_init__, model_wide_kwargs, touching `AttnConfig, __post_init__, model_wide_kwargs`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3 (8 lines); hunks: -431,9 +431,11 @@ def workspace_bytes(self) -> int:; -444,7 +446,7 @@ def pool_options(self) -> Glm53FlashPoolOptions:; symbols: workspace_bytes, pool_options, touching `workspace_bytes, pool_options`.
- Code diff details:
  - `test/runtime/test_dots3_note_cache.py` modified +5/-1 (6 lines); hunks: -85,6 +85,7 @@ def _recipe(*, draft_layers: int, pd: bool):; -392,6 +393,7 @@ def test_scheduler_reuses_both_history_groups():; symbols: _recipe, test_scheduler_reuses_both_history_groups, dots_runtime
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7 (24 lines); hunks: -178,8 +178,12 @@ def setup_for_layers(; -497,13 +501,19 @@ def scheduler_limits(self) -> SchedulerLimits:; symbols: setup_for_layers, scheduler_limits
  - `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2 (16 lines); hunks: -204,6 +204,8 @@ class AttnConfig:; -235,6 +237,13 @@ class AttnConfig:; symbols: AttnConfig, __post_init__, model_wide_kwargs
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3 (8 lines); hunks: -431,9 +431,11 @@ def workspace_bytes(self) -> int:; -444,7 +446,7 @@ def pool_options(self) -> Glm53FlashPoolOptions:; symbols: workspace_bytes, pool_options
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +4/-2 (6 lines); hunks: -145,7 +145,8 @@ class SchedulerLimits:; -177,7 +178,8 @@ def capacity_model(; symbols: SchedulerLimits, capacity_model
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_dots3_note_cache.py` modified +5/-1
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7; `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +4/-2; `python/tokenspeed/runtime/layers/attention/backends/specific/inkling.py` modified +2/-2; `python/tokenspeed/runtime/execution/model_executor.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3511 - build: serve the scheduler Python API from tokenspeed-engine

- Link: https://github.com/lightseekorg/tokenspeed/pull/3511
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_dots3_note_cache.py`; associated commits `cf1e2923f79d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +276/-230, 1246 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_dots3_note_cache.py` modified +1/-1 (2 lines); hunks: -373,7 +373,7 @@ def test_router_rejects_a_global_page_override():; symbols: test_router_rejects_a_global_page_override, test_scheduler_reuses_both_history_groups, touching `test_router_rejects_a_global_page_override, test_scheduler_reuses_both_history_groups`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7; `tokenspeed-engine/python/tokenspeed_engine/scheduler.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _forward_batch_repr, touching `_forward_batch_repr`; `tokenspeed-engine/README.md` modified +4/-3 (7 lines); hunks: -95,9 +95,10 @@ repository root. It builds both native extensions and the sch....
- Code diff details:
  - `test/runtime/test_dots3_note_cache.py` modified +1/-1 (2 lines); hunks: -373,7 +373,7 @@ def test_router_rejects_a_global_page_override():; symbols: test_router_rejects_a_global_page_override, test_scheduler_reuses_both_history_groups
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7
  - `tokenspeed-engine/python/tokenspeed_engine/scheduler.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _forward_batch_repr
  - `tokenspeed-engine/README.md` modified +4/-3 (7 lines); hunks: -95,9 +95,10 @@ repository root. It builds both native extensions and the sch...
  - `python/tokenspeed/runtime/cache/l3/config.py` modified +2/-2 (4 lines); hunks: -30,7 +30,7; -53,7 +53,7 @@ class StorageRuntimeConfig:; symbols: StorageRuntimeConfig, from_extra_config
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_dots3_note_cache.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +1/-1; `tokenspeed-engine/python/tokenspeed_engine/scheduler.py` added +112/-0; `tokenspeed-engine/README.md` modified +4/-3; `python/tokenspeed/runtime/cache/l3/config.py` modified +2/-2; `python/tokenspeed/runtime/cache/l2/executor.py` modified +1/-1; `python/tokenspeed/runtime/engine/rank_setup.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3614 - refactor(attention): pass extend_with_prefix to the MLA prefill hook

- Link: https://github.com/lightseekorg/tokenspeed/pull/3614
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py`, `test/runtime/test_dots3_note_cache.py`; associated commits `1df4f4ba287d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +58/-12, 204 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +3/-0 (3 lines); hunks: -91,6 +91,8 @@ def _init_prefill_metadata(; -121,6 +123,7 @@ def _init_prefill_metadata(; symbols: _init_prefill_metadata, touching `_init_prefill_metadata`; `test/runtime/test_dots3_note_cache.py` modified +17/-2 (19 lines); hunks: -526,7 +526,14 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):; -557,6 +564,7 @@ def test_swa_leaf_cold_prefill_masks_the_left_boundary(swa_l...; symbols: test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize, touching `test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +3/-0 (3 lines); hunks: -91,6 +91,8 @@ def _init_prefill_metadata(; -121,6 +123,7 @@ def _init_prefill_metadata(; symbols: _init_prefill_metadata
  - `test/runtime/test_dots3_note_cache.py` modified +17/-2 (19 lines); hunks: -526,7 +526,14 @@ def test_swa_prefill_gathers_only_live_window_pages(swa_leaf):; -557,6 +564,7 @@ def test_swa_leaf_cold_prefill_masks_the_left_boundary(swa_l...; symbols: test_swa_prefill_gathers_only_live_window_pages, test_swa_leaf_cold_prefill_masks_the_left_boundary, initialize
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/dots3_note.py` modified +3/-0
  - tests: `test/runtime/test_dots3_note_cache.py` modified +17/-2
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4014 - feat(dsa): support BF16 indexer logits

- Link: https://github.com/lightseekorg/tokenspeed/pull/4014
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/dots3_note.py`, `test/runtime/test_dots3_note_cache.py`; associated commits `8f57dcaa5818`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +951/-137, 3497 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/dots3_note.py` modified +2/-0 (2 lines); hunks: -358,6 +358,7 @@ def _dsa_prefill(self, query, index_q, weights, ctx, leaf):; -391,6 +392,7 @@ def _dsa_decode_topk(self, index_q, weights, ctx, leaf):; symbols: _dsa_prefill, _dsa_decode_topk, touching `_dsa_prefill, _dsa_decode_topk`; `test/runtime/test_dots3_note_cache.py` modified +1/-0 (1 lines); hunks: -76,6 +76,7 @@ def _recipe(*, draft_layers: int, pd: bool):; symbols: _recipe, touching `_recipe`.
- Code diff details:
  - `python/tokenspeed/runtime/models/dots3_note.py` modified +2/-0 (2 lines); hunks: -358,6 +358,7 @@ def _dsa_prefill(self, query, index_q, weights, ctx, leaf):; -391,6 +392,7 @@ def _dsa_decode_topk(self, index_q, weights, ctx, leaf):; symbols: _dsa_prefill, _dsa_decode_topk
  - `test/runtime/test_dots3_note_cache.py` modified +1/-0 (1 lines); hunks: -76,6 +76,7 @@ def _recipe(*, draft_layers: int, pd: bool):; symbols: _recipe
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` modified +2/-0
  - tests: `test/runtime/test_dots3_note_cache.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4158 - feat(moe): fuse the router and the shared expert into MoEBlock

- Link: https://github.com/lightseekorg/tokenspeed/pull/4158
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/dots3_note.py`; associated commits `add736c8c0ea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +541/-19, 712 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/dots3_note.py` modified +3/-0 (3 lines); hunks: -542,6 +542,9 @@ def resolve_mlp(self, prefix: str) -> nn.Module:; symbols: resolve_mlp, touching `resolve_mlp`.
- Code diff details:
  - `python/tokenspeed/runtime/models/dots3_note.py` modified +3/-0 (3 lines); hunks: -542,6 +542,9 @@ def resolve_mlp(self, prefix: str) -> nn.Module:; symbols: resolve_mlp
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/dots3_note.py
@@ -542,6 +542,9 @@ def resolve_mlp(self, prefix: str) -> nn.Module:
+            # The fused router kernel rounds logits to the weight dtype;
+            # this router keeps them in FP32.
+            mlp.router_topk_fused = False
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/dots3_note.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/dots3_note.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4259 - perf(glm5): faster MTP draft step; fix the NextN draft embedding under TP

- Link: https://github.com/lightseekorg/tokenspeed/pull/4259
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_dots3_note_nextn.py`; associated commits `07980bc6935a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +688/-41, 956 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_dots3_note_nextn.py` modified +6/-1 (7 lines); hunks: -28,6 +28,7; -38,7 +39,11 @@ def test_draft_loader_preserves_own_embedding_and_shares_only...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head, touching `test_draft_loader_preserves_own_embedding_and_shares_only_head`; `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +53/-15 (68 lines); hunks: -26,6 +26,7; -35,7 +36,7; symbols: __init__, forward, eh_proj_input, DeepseekNextNWeights, touching `__init__, forward, eh_proj_input`; `python/tokenspeed/runtime/layers/vocab_parallel_embedding.py` modified +25/-0 (25 lines); hunks: -469,6 +469,31 @@ def weight_loader(self, param: Parameter, loaded_weight: to...; symbols: weight_loader, alias_weight, _fused_shard_gather, touching `weight_loader, alias_weight, _fused_shard_gather`; `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +10/-12 (22 lines); hunks: -70,22 +70,20 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `test/runtime/test_dots3_note_nextn.py` modified +6/-1 (7 lines); hunks: -28,6 +28,7; -38,7 +39,11 @@ def test_draft_loader_preserves_own_embedding_and_shares_only...; symbols: test_draft_loader_preserves_own_embedding_and_shares_only_head
  - `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +53/-15 (68 lines); hunks: -26,6 +26,7; -35,7 +36,7; symbols: __init__, forward, eh_proj_input, DeepseekNextNWeights
  - `python/tokenspeed/runtime/layers/vocab_parallel_embedding.py` modified +25/-0 (25 lines); hunks: -469,6 +469,31 @@ def weight_loader(self, param: Parameter, loaded_weight: to...; symbols: weight_loader, alias_weight, _fused_shard_gather
  - `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +10/-12 (22 lines); hunks: -70,22 +70,20 @@ def forward(; symbols: forward
  - `python/tokenspeed/runtime/models/deepseek_v3.py` modified +0/-8 (8 lines); hunks: -2293,14 +2293,6 @@ def post_load_weights(self):; symbols: post_load_weights, get_embed_and_head, set_embed_and_head, get_model_config_for_expert_location
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_dots3_note_nextn.py` modified +6/-1
  - runtime: `python/tokenspeed/runtime/models/deepseek_nextn.py` modified +53/-15; `python/tokenspeed/runtime/layers/vocab_parallel_embedding.py` modified +25/-0; `python/tokenspeed/runtime/models/glm_moe_dsa_nextn.py` modified +10/-12; `python/tokenspeed/runtime/models/deepseek_v3.py` modified +0/-8; `python/tokenspeed/runtime/models/base/causal_lm.py` modified +1/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/triton.py` modified +176/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_dots3_note_nextn.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
