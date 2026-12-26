# vLLM IQuest Q1/LoopCoder Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `vllm/model_executor/models/iquest_loopcoder.py` | [#31575](https://github.com/vllm-project/vllm/pull/31575), [#31916](https://github.com/vllm-project/vllm/pull/31916), [#32064](https://github.com/vllm-project/vllm/pull/32064), [#33063](https://github.com/vllm-project/vllm/pull/33063), [#43167](https://github.com/vllm-project/vllm/pull/43167), [#51665](https://github.com/vllm-project/vllm/pull/51665), [#52136](https://github.com/vllm-project/vllm/pull/52136), [#52147](https://github.com/vllm-project/vllm/pull/52147), [#54079](https://github.com/vllm-project/vllm/pull/54079), [#58550](https://github.com/vllm-project/vllm/pull/58550), [#64528](https://github.com/vllm-project/vllm/pull/64528), [#66834](https://github.com/vllm-project/vllm/pull/66834), ... (13 total) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 13
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 14
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-01-08 | [#31575](https://github.com/vllm-project/vllm/pull/31575) | merged | [Model] Support IQuestCoder model | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-01-09 | [#31916](https://github.com/vllm-project/vllm/pull/31916) | merged | [1/N][Attention] Restructure attention: move files | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-01-26 | [#33063](https://github.com/vllm-project/vllm/pull/33063) | merged | [Chore] Update type annotation of `input_ids` in model forward | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-01-27 | [#32064](https://github.com/vllm-project/vllm/pull/32064) | merged | [5/N][Attention] Finish eliminating `vllm/attention` folder | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-06-05 | [#43167](https://github.com/vllm-project/vllm/pull/43167) | merged | Remove KV cache scale boilerplate from model weight loading methods | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-08-13 | [#52147](https://github.com/vllm-project/vllm/pull/52147) | merged | Standardise weight tying on `ParallelLMHead.tie_weights` | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-08-20 | [#51665](https://github.com/vllm-project/vllm/pull/51665) | merged | Fix weight tying | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-08-28 | [#54079](https://github.com/vllm-project/vllm/pull/54079) | merged | [Mypy] Fix mypy typing for model interfaces and H/I models | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-09-16 | [#52136](https://github.com/vllm-project/vllm/pull/52136) | merged | [Docs] Add `pydocstyle` to the `ruff` rules | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-09-24 | [#58550](https://github.com/vllm-project/vllm/pull/58550) | merged | [Chore] Use Transformers v5 names and drop redundant processor `use_fast` | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-11-07 | [#64528](https://github.com/vllm-project/vllm/pull/64528) | merged | [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405 | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-11 | [#66834](https://github.com/vllm-project/vllm/pull/66834) | merged | [Chore] Remove the dual-chunk attention leftovers | `vllm/model_executor/models/iquest_loopcoder.py` |
| 2026-11-24 | [#69703](https://github.com/vllm-project/vllm/pull/69703) | merged | [Model] Decouple Afmoe, Jamba and IQuestLoopCoder from llama.py | `vllm/model_executor/models/iquest_loopcoder.py` |

## Per-PR Diff Audit Cards

### PR #31575 - [Model] Support IQuestCoder model

- Link: https://github.com/vllm-project/vllm/pull/31575
- Status/date: merged / 2026-01-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `fe86be66c555`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +605/-0, 627 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` added +595/-0 (595 lines); hunks: -0,0 +1,595; symbols: LoopCoderAttention, __init__, forward, LoopCoderDecoderLayer, touching `LoopCoderAttention, __init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` added +595/-0 (595 lines); hunks: -0,0 +1,595; symbols: LoopCoderAttention, __init__, forward, LoopCoderDecoderLayer
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -0,0 +1,595 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` added +595/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31916 - [1/N][Attention] Restructure attention: move files

- Link: https://github.com/vllm-project/vllm/pull/31916
- Status/date: merged / 2026-01-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `2612ba9285d8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 195 files, +425/-395, 3157 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -24,7 +24,6; -48,6 +47,7.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -24,7 +24,6; -48,6 +47,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -24,7 +24,6 @@
-from vllm.attention.backends.abstract import AttentionType
@@ -48,6 +47,7 @@
+from vllm.v1.attention.backend import AttentionType
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33063 - [Chore] Update type annotation of `input_ids` in model forward

- Link: https://github.com/vllm-project/vllm/pull/33063
- Status/date: merged / 2026-01-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `dcd80206b7a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 164 files, +243/-241, 2158 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -438,7 +438,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -570,7 +570,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward, touching `embed_input_ids, forward`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +2/-2 (4 lines); hunks: -438,7 +438,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; -570,7 +570,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch....; symbols: embed_input_ids, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -438,7 +438,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
@@ -570,7 +570,7 @@ def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32064 - [5/N][Attention] Finish eliminating `vllm/attention` folder

- Link: https://github.com/vllm-project/vllm/pull/32064
- Status/date: merged / 2026-01-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `a608b4c6c2b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 151 files, +585/-527, 2850 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -24,10 +24,10.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1 (2 lines); hunks: -24,10 +24,10
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -24,10 +24,10 @@
-from vllm.attention.layer import Attention
+from vllm.model_executor.layers.attention import Attention
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43167 - Remove KV cache scale boilerplate from model weight loading methods

- Link: https://github.com/vllm-project/vllm/pull/43167
- Status/date: merged / 2026-06-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `62215e72c6ff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +88/-731, 1251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-12 (12 lines); hunks: -476,18 +476,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-12 (12 lines); hunks: -476,18 +476,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -476,18 +476,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-            if self.quant_config is not None and (
-                scale_name := self.quant_config.get_cache_scale(name)
-            ):
-                # Loading kv cache quantization scales
-                param = params_dict[scale_name]
-                weight_loader = getattr(param, "weight_loader", default_weight_loader)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-12
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52147 - Standardise weight tying on `ParallelLMHead.tie_weights`

- Link: https://github.com/vllm-project/vllm/pull/52147
- Status/date: merged / 2026-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `80d6d557f307`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +191/-214, 820 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +7/-8 (15 lines); hunks: -541,15 +541,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +7/-8 (15 lines); hunks: -541,15 +541,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -541,15 +541,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        self.lm_head = ParallelLMHead(
+            config.vocab_size,
+            config.hidden_size,
+            quant_config=quant_config,
+            prefix=maybe_prefix(prefix, "lm_head"),
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +7/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51665 - Fix weight tying

- Link: https://github.com/vllm-project/vllm/pull/51665
- Status/date: merged / 2026-08-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `f0c14b4f776b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 70 files, +526/-238, 1287 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-4 (5 lines); hunks: -575,8 +575,5 @@ def compute_logits(; symbols: compute_logits, load_weights, touching `compute_logits, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-4 (5 lines); hunks: -575,8 +575,5 @@ def compute_logits(; symbols: compute_logits, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -575,8 +575,5 @@ def compute_logits(
-        loader = AutoWeightsLoader(
-            self,
-            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
-        )
+        loader = AutoWeightsLoader(self)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54079 - [Mypy] Fix mypy typing for model interfaces and H/I models

- Link: https://github.com/vllm-project/vllm/pull/54079
- Status/date: merged / 2026-08-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `21fa2c5a2a47`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +222/-137, 983 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +10/-6 (16 lines); hunks: -16,7 +16,7; -487,11 +487,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +10/-6 (16 lines); hunks: -16,7 +16,7; -487,11 +487,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -16,7 +16,7 @@
-from collections.abc import Iterable
+from collections.abc import Callable, Iterable
@@ -487,11 +487,14 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                    name = maybe_remap_kv_scale_name(name, params_dict)
-                    if name is None:
+                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +10/-6
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- Link: https://github.com/vllm-project/vllm/pull/52136
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `8c1557a79c53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2002 files, +15050/-14295, 84301 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-0 (1 lines); hunks: -321,6 +321,7 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-0 (1 lines); hunks: -321,6 +321,7 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -321,6 +321,7 @@ def forward(self, query: torch.Tensor) -> torch.Tensor:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58550 - [Chore] Use Transformers v5 names and drop redundant processor `use_fast`

- Link: https://github.com/vllm-project/vllm/pull/58550
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `d881812500b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 218 files, +869/-813, 6698 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -22,7 +22,7; -60,7 +60,7; symbols: LoopCoderAttention, __init__, forward, LoopCoderDecoderLayer, touching `LoopCoderAttention, __init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +3/-3 (6 lines); hunks: -22,7 +22,7; -60,7 +60,7; symbols: LoopCoderAttention, __init__, forward, LoopCoderDecoderLayer
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -22,7 +22,7 @@
-from transformers import PretrainedConfig
+from transformers import PreTrainedConfig
@@ -60,7 +60,7 @@
-        config: PretrainedConfig,
+        config: PreTrainedConfig,
@@ -210,7 +210,7 @@ def forward(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64528 - [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405

- Link: https://github.com/vllm-project/vllm/pull/64528
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `690364833e80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 286 files, +1345/-954, 5976 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +4/-6 (10 lines); hunks: -386,12 +386,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +4/-6 (10 lines); hunks: -386,12 +386,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -386,12 +386,10 @@ def __init__(
-                "This model uses sliding window but `max_window_layers` = {} "
-                "is less than `num_hidden_layers` = {}. Please open an issue "
-                "to discuss this feature.".format(
-                    config.max_window_layers,
-                    config.num_hidden_layers,
-                )
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +4/-6
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `1bd28e713bb9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +78/-100, 268 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \; `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm; `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:; `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \.
- Code diff details:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- Risk and verification: The selected diff files include tests in `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66834 - [Chore] Remove the dual-chunk attention leftovers

- Link: https://github.com/vllm-project/vllm/pull/66834
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `61efa50b1660`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +13/-479, 1066 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-14 (14 lines); hunks: -18,7 +18,6; -69,7 +68,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-14 (14 lines); hunks: -18,7 +18,6; -69,7 +68,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -18,7 +18,6 @@
-from typing import Any
@@ -69,7 +68,6 @@ def __init__(
-        dual_chunk_attention_config: dict[str, Any] | None = None,
@@ -93,7 +91,6 @@ def __init__(
-        self.dual_chunk_attention_config = dual_chunk_attention_config
@@ -124,7 +121,6 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +0/-14
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69703 - [Model] Decouple Afmoe, Jamba and IQuestLoopCoder from llama.py

- Link: https://github.com/vllm-project/vllm/pull/69703
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/iquest_loopcoder.py`; associated commits `850fd21d7523`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +123/-4, 217 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/iquest_loopcoder.py` modified +41/-2 (43 lines); hunks: -26,10 +26,13; -44,7 +47,6; symbols: IQuestLoopCoderMLP, __init__, forward, LoopCoderAttention, touching `IQuestLoopCoderMLP, __init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/iquest_loopcoder.py` modified +41/-2 (43 lines); hunks: -26,10 +26,13; -44,7 +47,6; symbols: IQuestLoopCoderMLP, __init__, forward, LoopCoderAttention
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/iquest_loopcoder.py
@@ -26,10 +26,13 @@
+from vllm.model_executor.layers.activation import SiluAndMul
+from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
+    MergedColumnParallelLinear,
@@ -44,7 +47,6 @@
-from vllm.model_executor.models.llama import LlamaMLP
@@ -56,6 +58,43 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/iquest_loopcoder.py` modified +41/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/iquest_loopcoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
