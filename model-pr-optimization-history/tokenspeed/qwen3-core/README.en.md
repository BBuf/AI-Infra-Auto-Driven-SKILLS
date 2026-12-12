# TokenSpeed Qwen3 Core Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `python/tokenspeed/runtime/configs/qwen3_moe_config.py` | [#181](https://github.com/lightseekorg/tokenspeed/pull/181) |
| `python/tokenspeed/runtime/models/qwen3.py` | [#80](https://github.com/lightseekorg/tokenspeed/pull/80), [#81](https://github.com/lightseekorg/tokenspeed/pull/81), [#1281](https://github.com/lightseekorg/tokenspeed/pull/1281), [#3131](https://github.com/lightseekorg/tokenspeed/pull/3131), [#3175](https://github.com/lightseekorg/tokenspeed/pull/3175), [#3192](https://github.com/lightseekorg/tokenspeed/pull/3192) |
| `python/tokenspeed/runtime/models/qwen3_moe.py` | [#181](https://github.com/lightseekorg/tokenspeed/pull/181), [#1713](https://github.com/lightseekorg/tokenspeed/pull/1713), [#3131](https://github.com/lightseekorg/tokenspeed/pull/3131), [#3192](https://github.com/lightseekorg/tokenspeed/pull/3192) |
| `test/runtime/models/test_qwen3_moe_models.py` | [#181](https://github.com/lightseekorg/tokenspeed/pull/181), [#3192](https://github.com/lightseekorg/tokenspeed/pull/3192) |

## PR Coverage Summary

- Git timeline checked through [d7261b01b962](https://github.com/lightseekorg/tokenspeed/commit/d7261b01b9626ac04e12c3f8becded104a4cf68c) on 2026-12-12
- Git-traced PRs: 8
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 8
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-05-11 | [#80](https://github.com/lightseekorg/tokenspeed/pull/80) | merged | fix(qwen3): plumb tensor-parallel info through MLP layers | `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-05-19 | [#181](https://github.com/lightseekorg/tokenspeed/pull/181) | merged | feat(qwen3): add Qwen3 MoE causal LM support | `python/tokenspeed/runtime/models/qwen3_moe.py`, `test/runtime/models/test_qwen3_moe_models.py`, `python/tokenspeed/runtime/configs/qwen3_moe_config.py` |
| 2026-05-19 | [#81](https://github.com/lightseekorg/tokenspeed/pull/81) | merged | perf(qwen3): cut H100 decode kernel time -8% with fused stride-aware kernels | `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-08-29 | [#1281](https://github.com/lightseekorg/tokenspeed/pull/1281) | merged | feat(npu): support qwen3-0.6B on ascend | `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-09-22 | [#1713](https://github.com/lightseekorg/tokenspeed/pull/1713) | merged | fix(qwen3.5 moe): shard Qwen shared experts over the MoE reduction group | `python/tokenspeed/runtime/models/qwen3_moe.py` |
| 2026-11-07 | [#3131](https://github.com/lightseekorg/tokenspeed/pull/3131) | merged | refactor(models): load Llama, Qwen3 and Qwen3-MoE weights through BaseCausalLM | `python/tokenspeed/runtime/models/qwen3_moe.py`, `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-11-08 | [#3175](https://github.com/lightseekorg/tokenspeed/pull/3175) | merged | refactor(models): load Qwen3-Omni through the shared causal-LM loader | `python/tokenspeed/runtime/models/qwen3.py` |
| 2026-11-08 | [#3192](https://github.com/lightseekorg/tokenspeed/pull/3192) | merged | refactor(models): run Qwen3 and Qwen3-MoE on the shared decoder layer | `python/tokenspeed/runtime/models/qwen3.py`, `python/tokenspeed/runtime/models/qwen3_moe.py`, `test/runtime/models/test_qwen3_moe_models.py` |

## Per-PR Diff Audit Cards

### PR #80 - fix(qwen3): plumb tensor-parallel info through MLP layers

- Link: https://github.com/lightseekorg/tokenspeed/pull/80
- Status/date: merged / 2026-05-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3.py`; associated commits `023b706bf893`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +15/-3, 67 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen3.py` modified +15/-3 (18 lines); hunks: -61,20 +61,29 @@ def __init__(; -253,6 +262,9 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +15/-3 (18 lines); hunks: -61,20 +61,29 @@ def __init__(; -253,6 +262,9 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -61,20 +61,29 @@ def __init__(
+        tp_rank: int | None = None,
+        tp_size: int | None = None,
+        tp_group: tuple[int, ...] | None = None,
+            tp_rank=tp_rank,
+            tp_size=tp_size,
+            tp_group=tp_group,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +15/-3
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/qwen3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #181 - feat(qwen3): add Qwen3 MoE causal LM support

- Link: https://github.com/lightseekorg/tokenspeed/pull/181
- Status/date: merged / 2026-05-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/qwen3_moe_config.py`, `python/tokenspeed/runtime/models/qwen3_moe.py`, `test/runtime/models/test_qwen3_moe_models.py`; associated commits `0db115ff6004`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +610/-0, 645 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen3_moe.py` added +309/-0 (309 lines); hunks: -0,0 +1,309; symbols: Qwen3MoeDecoderLayer, __init__, forward, forward_mlp, touching `Qwen3MoeDecoderLayer, __init__, forward`; `test/runtime/models/test_qwen3_moe_models.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: _tiny_qwen3_moe_config, _single_rank_mapping, _ep_rank_mapping, TestQwen3MoeConfig, touching `_tiny_qwen3_moe_config, _single_rank_mapping, _ep_rank_mapping`; `python/tokenspeed/runtime/configs/qwen3_moe_config.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: Qwen3MoeConfig, __init__, touching `Qwen3MoeConfig, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen3_moe.py` added +309/-0 (309 lines); hunks: -0,0 +1,309; symbols: Qwen3MoeDecoderLayer, __init__, forward, forward_mlp
  - `test/runtime/models/test_qwen3_moe_models.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: _tiny_qwen3_moe_config, _single_rank_mapping, _ep_rank_mapping, TestQwen3MoeConfig
  - `python/tokenspeed/runtime/configs/qwen3_moe_config.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: Qwen3MoeConfig, __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen3_moe.py
@@ -0,0 +1,309 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_qwen3_moe_models.py
@@ -0,0 +1,223 @@
+import json
+import unittest
+import torch
+from torch import nn
+from tokenspeed.runtime.configs.qwen3_moe_config import Qwen3MoeConfig
+from tokenspeed.runtime.distributed.mapping import Mapping
diff -- python/tokenspeed/runtime/configs/qwen3_moe_config.py
@@ -0,0 +1,56 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen3_moe.py` added +309/-0; `python/tokenspeed/runtime/configs/qwen3_moe_config.py` added +56/-0
  - tests: `test/runtime/models/test_qwen3_moe_models.py` added +223/-0
- Risk and verification: The diff ships test coverage in `test/runtime/models/test_qwen3_moe_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #81 - perf(qwen3): cut H100 decode kernel time -8% with fused stride-aware kernels

- Link: https://github.com/lightseekorg/tokenspeed/pull/81
- Status/date: merged / 2026-05-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3.py`; associated commits `bc3398665502`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +317/-22, 499 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen3.py` modified +8/-7 (15 lines); hunks: -26,6 +26,7; -187,13 +188,13 @@ def __init__(; symbols: __init__, _apply_qk_norm, _rotate_half, touching `__init__, _apply_qk_norm, _rotate_half`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +8/-7 (15 lines); hunks: -26,6 +26,7; -187,13 +188,13 @@ def __init__(; symbols: __init__, _apply_qk_norm, _rotate_half
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -26,6 +26,7 @@
+from tokenspeed_kernel.ops.layernorm.triton import qk_rmsnorm
@@ -187,13 +188,13 @@ def __init__(
-        q_by_head = q.reshape(-1, self.head_dim)
-        q_by_head = self.q_norm(q_by_head)
-        q = q_by_head.view(q.shape)
-        k_by_head = k.reshape(-1, self.head_dim)
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +8/-7
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/qwen3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #1281 - feat(npu): support qwen3-0.6B on ascend

- Link: https://github.com/lightseekorg/tokenspeed/pull/1281
- Status/date: merged / 2026-08-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3.py`; associated commits `c006baf2dc07`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 55 files, +2339/-138, 3091 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen3.py` modified +2/-1 (3 lines); hunks: -26,7 +26,7; -180,6 +180,7 @@ def __init__(; symbols: __init__, _apply_qk_norm, touching `__init__, _apply_qk_norm`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +2/-1 (3 lines); hunks: -26,7 +26,7; -180,6 +180,7 @@ def __init__(; symbols: __init__, _apply_qk_norm
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -26,7 +26,7 @@
-from tokenspeed_kernel.ops.layernorm.triton import qk_rmsnorm
+from tokenspeed_kernel.ops.layernorm import qk_rmsnorm
@@ -180,6 +180,7 @@ def __init__(
+            group_id=config.layer_types[layer_id],
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +2/-1
- Risk and verification: The diff ships test coverage in `test/ci_system/install_triton_ascend.sh`, `test/ci_system/verify_triton_ascend.py`, `test/runtime/distributed/test_hccl_backend.py`, `test/runtime/layers/test_npu_attention_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1713 - fix(qwen3.5 moe): shard Qwen shared experts over the MoE reduction group

- Link: https://github.com/lightseekorg/tokenspeed/pull/1713
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3_moe.py`; associated commits `0722ff403d8b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +88/-1, 169 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen3_moe.py` modified +1/-0 (1 lines); hunks: -77,6 +77,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen3_moe.py` modified +1/-0 (1 lines); hunks: -77,6 +77,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen3_moe.py
@@ -77,6 +77,7 @@ def __init__(
+                parallelism="dense",
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen3_moe.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `test/runtime/models/test_qwen3_5_shared_expert_dp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3131 - refactor(models): load Llama, Qwen3 and Qwen3-MoE weights through BaseCausalLM

- Link: https://github.com/lightseekorg/tokenspeed/pull/3131
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3.py`, `python/tokenspeed/runtime/models/qwen3_moe.py`; associated commits `7f89a8500a6b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +208/-168, 497 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen3_moe.py` modified +4/-67 (71 lines); hunks: -22,8 +22,6; -32,10 +30,10; symbols: forward, Qwen3MoeForCausalLM, load_weights, get_expert_checkpoint_loader, touching `forward, Qwen3MoeForCausalLM, load_weights`; `python/tokenspeed/runtime/models/qwen3.py` modified +9/-49 (58 lines); hunks: -43,9 +43,6; -360,59 +357,22 @@ def __init__(; symbols: __init__, get_input_embeddings, load_weights, get_stacked_params_mapping, touching `__init__, get_input_embeddings, load_weights`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen3_moe.py` modified +4/-67 (71 lines); hunks: -22,8 +22,6; -32,10 +30,10; symbols: forward, Qwen3MoeForCausalLM, load_weights, get_expert_checkpoint_loader
  - `python/tokenspeed/runtime/models/qwen3.py` modified +9/-49 (58 lines); hunks: -43,9 +43,6; -360,59 +357,22 @@ def __init__(; symbols: __init__, get_input_embeddings, load_weights, get_stacked_params_mapping
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen3_moe.py
@@ -22,8 +22,6 @@
-from collections.abc import Iterable
@@ -32,10 +30,10 @@
+    MoECheckpointLoader,
-from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
@@ -196,30 +194,9 @@ def forward(
-    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -43,9 +43,6 @@
-from tokenspeed.runtime.model_loader.weight_utils import (
-    default_weight_loader,
-)
@@ -360,59 +357,22 @@ def __init__(
-    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
-        stacked_params_mapping = [
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen3_moe.py` modified +4/-67; `python/tokenspeed/runtime/models/qwen3.py` modified +9/-49
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/qwen3_moe.py`, `python/tokenspeed/runtime/models/qwen3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3175 - refactor(models): load Qwen3-Omni through the shared causal-LM loader

- Link: https://github.com/lightseekorg/tokenspeed/pull/3175
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3.py`; associated commits `7c9d0a0e7588`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +209/-112, 367 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen3.py` modified +6/-5 (11 lines); hunks: -358,12 +358,13 @@ def get_input_embeddings(self, input_ids: torch.Tensor) ->...; symbols: get_input_embeddings, get_stacked_params_mapping, load_weights, touching `get_input_embeddings, get_stacked_params_mapping, load_weights`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +6/-5 (11 lines); hunks: -358,12 +358,13 @@ def get_input_embeddings(self, input_ids: torch.Tensor) ->...; symbols: get_input_embeddings, get_stacked_params_mapping, load_weights
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -358,12 +358,13 @@ def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
+        # Dots keep an encoder's fused qkv_proj from matching v_proj.
-            ("qkv_proj", "q_proj", "q"),
-            ("qkv_proj", "k_proj", "k"),
-            ("qkv_proj", "v_proj", "v"),
-            ("gate_up_proj", "gate_proj", 0),
-            ("gate_up_proj", "up_proj", 1),
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +6/-5
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/qwen3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3192 - refactor(models): run Qwen3 and Qwen3-MoE on the shared decoder layer

- Link: https://github.com/lightseekorg/tokenspeed/pull/3192
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3.py`, `python/tokenspeed/runtime/models/qwen3_moe.py`, `test/runtime/models/test_qwen3_moe_models.py`; associated commits `a1007e0f1fe2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +100/-309, 548 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen3.py` modified +32/-167 (199 lines); hunks: -30,7 +30,6; -42,11 +41,13; symbols: Qwen3Attention, forward, Qwen3DecoderLayer, __init__, touching `Qwen3Attention, forward, Qwen3DecoderLayer`; `python/tokenspeed/runtime/models/qwen3_moe.py` modified +32/-130 (162 lines); hunks: -23,17 +23,14; -48,147 +45,52; symbols: Qwen3MoeDecoderLayer, __init__, is_moe_layer, is_prev_moe_layer, touching `Qwen3MoeDecoderLayer, __init__, is_moe_layer`; `test/runtime/models/test_qwen3_moe_models.py` modified +29/-3 (32 lines); hunks: -14,8 +14,8; -29,6 +29,7 @@ def _tiny_qwen3_moe_config() -> Qwen3MoeConfig:; symbols: _tiny_qwen3_moe_config, _single_rank_mapping, test_constructs_sparse_moe_layers_with_comm_manager, touching `_tiny_qwen3_moe_config, _single_rank_mapping, test_constructs_sparse_moe_layers_with_comm_manager`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen3.py` modified +32/-167 (199 lines); hunks: -30,7 +30,6; -42,11 +41,13; symbols: Qwen3Attention, forward, Qwen3DecoderLayer, __init__
  - `python/tokenspeed/runtime/models/qwen3_moe.py` modified +32/-130 (162 lines); hunks: -23,17 +23,14; -48,147 +45,52; symbols: Qwen3MoeDecoderLayer, __init__, is_moe_layer, is_prev_moe_layer
  - `test/runtime/models/test_qwen3_moe_models.py` modified +29/-3 (32 lines); hunks: -14,8 +14,8; -29,6 +29,7 @@ def _tiny_qwen3_moe_config() -> Qwen3MoeConfig:; symbols: _tiny_qwen3_moe_config, _single_rank_mapping, test_constructs_sparse_moe_layers_with_comm_manager
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -30,7 +30,6 @@
-from tokenspeed.runtime.distributed.comm_ops import all_reduce
@@ -42,11 +41,13 @@
-from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
-from tokenspeed.runtime.models.base import BaseCausalLM
+from tokenspeed.runtime.models.base import (
+    BaseCausalLM,
diff -- python/tokenspeed/runtime/models/qwen3_moe.py
@@ -23,17 +23,14 @@
+from torch import nn
-from tokenspeed.runtime.configs.qwen3_moe_config import Qwen3MoeConfig
-from tokenspeed.runtime.distributed.comm_manager import CommManager
-from tokenspeed.runtime.distributed.mapping import Mapping
-from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
@@ -48,147 +45,52 @@
diff -- test/runtime/models/test_qwen3_moe_models.py
@@ -14,8 +14,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +32/-167; `python/tokenspeed/runtime/models/qwen3_moe.py` modified +32/-130
  - tests: `test/runtime/models/test_qwen3_moe_models.py` modified +29/-3
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_qwen3_moe_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
