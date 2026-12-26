# vLLM Intern-S2 Preview/Mobius Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/internlm/Intern-S2-397B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `recipes/models/internlm/Intern-S2-Preview.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071) |
| `vllm/model_executor/models/interns2_mobius.py` | [#50685](https://github.com/vllm-project/vllm/pull/50685), [#51149](https://github.com/vllm-project/vllm/pull/51149), [#51289](https://github.com/vllm-project/vllm/pull/51289), [#51838](https://github.com/vllm-project/vllm/pull/51838), [#52147](https://github.com/vllm-project/vllm/pull/52147), [#54079](https://github.com/vllm-project/vllm/pull/54079), [#58234](https://github.com/vllm-project/vllm/pull/58234), [#58997](https://github.com/vllm-project/vllm/pull/58997), [#66827](https://github.com/vllm-project/vllm/pull/66827), [#70784](https://github.com/vllm-project/vllm/pull/70784), [#77097](https://github.com/vllm-project/vllm/pull/77097) |
| `vllm/model_executor/models/interns2_preview.py` | [#42705](https://github.com/vllm-project/vllm/pull/42705), [#53106](https://github.com/vllm-project/vllm/pull/53106) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 15
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 16
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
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

## Per-PR Diff Audit Cards

### PR #42705 - [Model] Support InternS2 Preview

- Link: https://github.com/vllm-project/vllm/pull/42705
- Status/date: merged / 2026-05-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_preview.py`; associated commits `faa4b76afae3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +60/-0, 96 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_preview.py` added +38/-0 (38 lines); hunks: -0,0 +1,38; symbols: InternS2PreviewProcessingInfo, get_hf_config, get_hf_processor, InternS2PreviewForConditionalGeneration, touching `InternS2PreviewProcessingInfo, get_hf_config, get_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/interns2_preview.py` added +38/-0 (38 lines); hunks: -0,0 +1,38; symbols: InternS2PreviewProcessingInfo, get_hf_config, get_hf_processor, InternS2PreviewForConditionalGeneration
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_preview.py` added +38/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_preview.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51149 - Interns2mobius support

- Link: https://github.com/vllm-project/vllm/pull/51149
- Status/date: merged / 2026-08-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `22013f74ffb0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +664/-3, 737 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` added +562/-0 (562 lines); hunks: -0,0 +1,562; symbols: InternS2MobiusProcessingInfo, InternS2MobiusMetaMoeBlock, __init__, forward, touching `InternS2MobiusProcessingInfo, InternS2MobiusMetaMoeBlock, __init__`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` added +562/-0 (562 lines); hunks: -0,0 +1,562; symbols: InternS2MobiusProcessingInfo, InternS2MobiusMetaMoeBlock, __init__, forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` added +562/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51838 - [Refactor] Delete dead code in models

- Link: https://github.com/vllm-project/vllm/pull/51838
- Status/date: merged / 2026-08-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `fd04edef3e62`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +34/-223, 593 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` modified +4/-11 (15 lines); hunks: -127,17 +127,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` modified +4/-11 (15 lines); hunks: -127,17 +127,10 @@ def forward(; symbols: forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +4/-11
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52147 - Standardise weight tying on `ParallelLMHead.tie_weights`

- Link: https://github.com/vllm-project/vllm/pull/52147
- Status/date: merged / 2026-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `80d6d557f307`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +191/-214, 820 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` modified +7/-8 (15 lines); hunks: -443,15 +443,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` modified +7/-8 (15 lines); hunks: -443,15 +443,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +7/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50685 - [Bugfix][Refactor] Keep Qwen3Next layer boundaries sequence parallel

- Link: https://github.com/vllm-project/vllm/pull/50685
- Status/date: merged / 2026-08-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `c05d75aaa95c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +75/-111, 389 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` modified +22/-35 (57 lines); hunks: -43,7 +43,7; -233,19 +233,14 @@ def forward(; symbols: forward, get_layer, embed_input_ids, use_sequence_parallel, touching `forward, get_layer, embed_input_ids`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` modified +22/-35 (57 lines); hunks: -43,7 +43,7; -233,19 +233,14 @@ def forward(; symbols: forward, get_layer, embed_input_ids, use_sequence_parallel
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +22/-35
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53106 - Reduce `AutoWeightsLoader` kwargs

- Link: https://github.com/vllm-project/vllm/pull/53106
- Status/date: merged / 2026-08-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_preview.py`; associated commits `1fe3a1571ac6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 84 files, +578/-569, 2465 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_preview.py` modified +9/-5 (14 lines); hunks: -13,7 +13,7; -30,9 +30,13 @@ def get_hf_processor(self, **kwargs: object) -> AutoProcessor:; symbols: InternS2PreviewProcessingInfo, get_hf_processor, InternS2PreviewForConditionalGeneration, load_weights, touching `InternS2PreviewProcessingInfo, get_hf_processor, InternS2PreviewForConditionalGeneration`.
- Code diff details:
  - `vllm/model_executor/models/interns2_preview.py` modified +9/-5 (14 lines); hunks: -13,7 +13,7; -30,9 +30,13 @@ def get_hf_processor(self, **kwargs: object) -> AutoProcessor:; symbols: InternS2PreviewProcessingInfo, get_hf_processor, InternS2PreviewForConditionalGeneration, load_weights
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_preview.py` modified +9/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_preview.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54079 - [Mypy] Fix mypy typing for model interfaces and H/I models

- Link: https://github.com/vllm-project/vllm/pull/54079
- Status/date: merged / 2026-08-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `21fa2c5a2a47`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +222/-137, 983 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` modified +1/-1 (2 lines); hunks: -476,7 +476,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` modified +1/-1 (2 lines); hunks: -476,7 +476,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -476,7 +476,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
-        multimodal_config = vllm_config.model_config.multimodal_config
+        multimodal_config = vllm_config.model_config.get_multimodal_config()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58234 - [MoE] Use GateLinear for all MoE models

- Link: https://github.com/vllm-project/vllm/pull/58234
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `de6674b0023b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +221/-225, 1257 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` modified +5/-4 (9 lines); hunks: -17,7 +17,10; -93,11 +96,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` modified +5/-4 (9 lines); hunks: -17,7 +17,10; -93,11 +96,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +5/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51289 - [Model] Extend device-side mm normalization to Qwen3VL/Qwen3.5/Qwen4Next

- Link: https://github.com/vllm-project/vllm/pull/51289
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `491f44adfa42`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +87/-25, 321 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` modified +2/-0 (2 lines); hunks: -21,6 +21,7; -496,6 +497,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` modified +2/-0 (2 lines); hunks: -21,6 +21,7; -496,6 +497,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -21,6 +21,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
@@ -496,6 +497,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
+                input_norm=build_mm_input_norm(self.model_config),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58997 - [Core] Remove deprecated mamba_cache_mode "all"

- Link: https://github.com/vllm-project/vllm/pull/58997
- Status/date: merged / 2026-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `cb6458c5ce61`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 45 files, +201/-1476, 2589 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` modified +0/-6 (6 lines); hunks: -418,12 +418,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` modified +0/-6 (6 lines); hunks: -418,12 +418,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -418,12 +418,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-        if vllm_config.cache_config.mamba_cache_mode == "all":
-            raise NotImplementedError(
-                "Intern-S2-Mobius does not support 'all' prefix caching; "
-                "use '--mamba-cache-mode=align' instead."
-            )
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +0/-6
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/internlm/Intern-S2-397B.yaml` added +253/-0 (253 lines); hunks: -0,0 +1,253; `recipes/models/internlm/Intern-S2-Preview.yaml` added +206/-0 (206 lines); hunks: -0,0 +1,206.
- Code diff details:
  - `recipes/models/internlm/Intern-S2-397B.yaml` added +253/-0 (253 lines); hunks: -0,0 +1,253
  - `recipes/models/internlm/Intern-S2-Preview.yaml` added +206/-0 (206 lines); hunks: -0,0 +1,206
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `recipes/models/internlm/Intern-S2-397B.yaml` added +253/-0; `recipes/models/internlm/Intern-S2-Preview.yaml` added +206/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml`, `vllm/model_executor/models/interns2_mobius.py`, `vllm/model_executor/models/interns2_preview.py`; associated commits `1bd28e713bb9`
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

### PR #66827 - [Transformers backend] Serve Qwen2-MoE with the Transformers modeling backend

- Link: https://github.com/vllm-project/vllm/pull/66827
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `8d5b613174f3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +20/-511, 691 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` modified +2/-2 (4 lines); hunks: -31,6 +31,7; -40,7 +41,6; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` modified +2/-2 (4 lines); hunks: -31,6 +31,7; -40,7 +41,6; symbols: __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67071 - [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases

- Link: https://github.com/vllm-project/vllm/pull/67071
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/internlm/Intern-S2-397B.yaml`, `recipes/models/internlm/Intern-S2-Preview.yaml`; associated commits `3b95523ed904`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 153 files, +199/-462, 2952 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/internlm/Intern-S2-397B.yaml` modified +1/-1 (2 lines); hunks: -234,7 +234,7 @@ guide: |; `recipes/models/internlm/Intern-S2-Preview.yaml` modified +1/-1 (2 lines); hunks: -196,7 +196,7 @@ guide: |; `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM, touching `LLM`; `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization, touching `CacheConfig, device_memory_utilization`.
- Code diff details:
  - `recipes/models/internlm/Intern-S2-397B.yaml` modified +1/-1 (2 lines); hunks: -234,7 +234,7 @@ guide: |
  - `recipes/models/internlm/Intern-S2-Preview.yaml` modified +1/-1 (2 lines); hunks: -196,7 +196,7 @@ guide: |
  - `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM
  - `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization
  - `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `recipes/models/internlm/Intern-S2-397B.yaml` modified +1/-1; `recipes/models/internlm/Intern-S2-Preview.yaml` modified +1/-1
  - runtime: `vllm/entrypoints/llm.py` modified +4/-0; `vllm/config/cache.py` modified +8/-1; `vllm/v1/core/kv_cache_planning.py` modified +7/-2; `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/entrypoints/llm.py`, `vllm/config/cache.py`, `vllm/v1/core/kv_cache_planning.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70784 - [Bugfix][Model] Initialize video pruning state for Qwen3.5

- Link: https://github.com/vllm-project/vllm/pull/70784
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `cd7499201457`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +9/-36, 108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/interns2_mobius.py` modified +1/-4 (5 lines); hunks: -478,10 +478,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/interns2_mobius.py` modified +1/-4 (5 lines); hunks: -478,10 +478,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -478,10 +478,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
-        self.is_multimodal_pruning_enabled = (
-            multimodal_config.is_multimodal_pruning_enabled()
-        )
-        self.video_pruning_rate = multimodal_config.video_pruning_rate
+        self._init_video_pruning(multimodal_config)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/interns2_mobius.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #77097 - [Model] Pass embed_tokens prefix to VocabParallelEmbedding across models and MTP heads

- Link: https://github.com/vllm-project/vllm/pull/77097
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/interns2_mobius.py`; associated commits `bec78a7df777`
- Generated inventory (not a manual audit): GitHub files API, 22 files, +26/-2, 182 patch lines available.

- `vllm/model_executor/models/interns2_mobius.py` modified +1/-0 (1 lines); hunks: -303,6 +303,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__

```diff
diff -- vllm/model_executor/models/interns2_mobius.py
@@ -303,6 +303,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
+            prefix=maybe_prefix(prefix, "embed_tokens"),
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
