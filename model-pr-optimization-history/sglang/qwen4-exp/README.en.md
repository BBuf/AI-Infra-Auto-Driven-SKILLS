# SGLang Qwen4-Exp (Qwen3.8-Flash-Next) Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` | [#39614](https://github.com/sgl-project/sglang/pull/39614), [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `python/sglang/srt/configs/qwen4_exp.py` | [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `python/sglang/srt/models/qwen4_exp.py` | [#37570](https://github.com/sgl-project/sglang/pull/37570), [#38878](https://github.com/sgl-project/sglang/pull/38878), [#38900](https://github.com/sgl-project/sglang/pull/38900), [#39928](https://github.com/sgl-project/sglang/pull/39928), [#40501](https://github.com/sgl-project/sglang/pull/40501), [#42175](https://github.com/sgl-project/sglang/pull/42175), [#42478](https://github.com/sgl-project/sglang/pull/42478), [#43032](https://github.com/sgl-project/sglang/pull/43032), [#43048](https://github.com/sgl-project/sglang/pull/43048), [#46248](https://github.com/sgl-project/sglang/pull/46248), [#46543](https://github.com/sgl-project/sglang/pull/46543), [#48648](https://github.com/sgl-project/sglang/pull/48648), ... (15 total) |
| `python/sglang/srt/models/qwen4_exp_mtp.py` | no retained PR matched this path |
| `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py` | [#44447](https://github.com/sgl-project/sglang/pull/44447) |
| `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py` | [#44447](https://github.com/sgl-project/sglang/pull/44447) |
| `test/registered/e2e/disaggregation/test_qwen4_exp_pd_prefill_cp.py` | no retained PR matched this path |
| `test/registered/e2e/models/test_qwen4_exp_models.py` | [#39662](https://github.com/sgl-project/sglang/pull/39662) |
| `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` | [#42478](https://github.com/sgl-project/sglang/pull/42478), [#43048](https://github.com/sgl-project/sglang/pull/43048) |

## PR Coverage Summary

- Git timeline checked through [1e14b05c1741](https://github.com/sgl-project/sglang/commit/1e14b05c174142c087e2c88ffc2545c8e673112c) on 2026-12-08
- Git-traced PRs: 19
- Extra PRs preserved from existing docs: 2
- Total PRs in this document: 21
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-09-16 | [#39662](https://github.com/sgl-project/sglang/pull/39662) | merged | [qwen 3.8 next] change the testing model in test_qwen4_exp_models.py | `test/registered/e2e/models/test_qwen4_exp_models.py` |
| 2026-09-17 | [#38878](https://github.com/sgl-project/sglang/pull/38878) | merged | [AMD] Load fused shared experts for Qwen4-Exp and Qwen3.5 MTP | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-09-20 | [#39928](https://github.com/sgl-project/sglang/pull/39928) | merged | [Qwen4-Exp] Build the offloaded PLE table on the meta device so --ple-offload-embedding never materialises it on the accelerator | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-09-22 | [#40501](https://github.com/sgl-project/sglang/pull/40501) | merged | [Qwen3.8-Next] Pipeline-parallel serving and PD-prefill MTP for Qwen4-Exp | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-09-30 | [#39614](https://github.com/sgl-project/sglang/pull/39614) | merged | [Qwen4-Exp] Optional fp8 (e4m3) storage for the compressed QSA indexer cache | `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` |
| 2026-10-04 | [#42478](https://github.com/sgl-project/sglang/pull/42478) | merged | [Refactor] Build the Qwen4 experimental decoders from stage boundaries | `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` |
| 2026-10-09 | [#42175](https://github.com/sgl-project/sglang/pull/42175) | merged | [Performance] Optimize Qwen3.8-Flash-Next BF16 decode on Blackwell | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-10-26 | [#46543](https://github.com/sgl-project/sglang/pull/46543) | merged | [Refactor] qwen4: Write QSA top-k and PLE batch breaks into caller-held outputs | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-05 | [#38900](https://github.com/sgl-project/sglang/pull/38900) | merged | [Fix] qwen4: Release loader parameter snapshot before quantization post-processing | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-07 | [#48689](https://github.com/sgl-project/sglang/pull/48689) | merged | [Feat] qwen4-exp: accept HMM devices for the file-backed PLE table | `test/registered/unit/models/test_qwen4_exp_ple_table.py`, `python/sglang/srt/models/qwen4_exp_ple_table.py` |
| 2026-11-10 | [#43032](https://github.com/sgl-project/sglang/pull/43032) | merged | [Feat] Qwen3.8-Flash-Next: Avoid padded PLE prefill activations | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-14 | [#50318](https://github.com/sgl-project/sglang/pull/50318) | merged | [Perf] qwen4-exp: gather prefill PLE rows on the host for the file-backed table | `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/models/test_qwen4_exp_ple_table.py`, `python/sglang/srt/models/qwen4_exp_ple_table.py` |
| 2026-11-15 | [#43048](https://github.com/sgl-project/sglang/pull/43048) | merged | [Feat] qwen4-exp: Support GR and PLE sequence parallelism | `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` |
| 2026-11-17 | [#37570](https://github.com/sgl-project/sglang/pull/37570) | merged | [Feat] [NPU] Qwen3.8-Flash-Next: Support graph replay, MTP, and Triton kernels | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-17 | [#44447](https://github.com/sgl-project/sglang/pull/44447) | merged | [Feat] KVShard: Enable KV cache sharding for Qwen3.8 Flash Next | `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py`, `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py`, `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` |
| 2026-11-19 | [#48249](https://github.com/sgl-project/sglang/pull/48249) | merged | [Perf] qwen4: pin the offloaded PLE table at its exact size | `python/sglang/srt/models/qwen4_exp_ple_table.py` |
| 2026-11-26 | [#46248](https://github.com/sgl-project/sglang/pull/46248) | merged | [Feat] hicache: Add unified Engram store and support Qwen4-Exp | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-28 | [#48648](https://github.com/sgl-project/sglang/pull/48648) | merged | [Perf] [AMD] Qwen4-Exp/HC: Fuse decode-sized hyper-connection norm and inject into FlyDSL mix | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-30 | [#51216](https://github.com/sgl-project/sglang/pull/51216) | merged | [Fix] qwen4: Align fused verify state rows with PP commit | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-03 | [#50024](https://github.com/sgl-project/sglang/pull/50024) | merged | [Perf] [AMD] Qwen3.8-Flash-Next: Pack the FP8 GDN input projections on ROCm | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-07 | [#55674](https://github.com/sgl-project/sglang/pull/55674) | merged | [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp | `python/sglang/srt/configs/qwen4_exp.py`, `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` |

## Per-PR Diff Audit Cards

### PR #39662 - [qwen 3.8 next] change the testing model in test_qwen4_exp_models.py

- Link: https://github.com/sgl-project/sglang/pull/39662
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_qwen4_exp_models.py`; associated commits `43390f63f57c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_qwen4_exp_models.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7.
- Code diff details:
  - `test/registered/e2e/models/test_qwen4_exp_models.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_qwen4_exp_models.py
@@ -15,7 +15,7 @@
-MODEL = "RadixArk/Qwen3.8-Flash-Next-NVFP4"
+MODEL = "nvidia/Qwen3.8-Flash-Next-NVFP4"
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_qwen4_exp_models.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `test/registered/e2e/models/test_qwen4_exp_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38878 - [AMD] Load fused shared experts for Qwen4-Exp and Qwen3.5 MTP

- Link: https://github.com/sgl-project/sglang/pull/38878
- Status/date: merged / 2026-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `11c35b8433e8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +37/-10, 96 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +24/-2 (26 lines); hunks: -61,7 +61,9; -1786,12 +1788,21 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights, load_qwen4_exp_ple_shard, touching `load_weights, load_qwen4_exp_ple_shard`.
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +24/-2 (26 lines); hunks: -61,7 +61,9; -1786,12 +1788,21 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights, load_qwen4_exp_ple_shard
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -61,7 +61,9 @@
-from sglang.srt.utils import logger
+from sglang.srt.utils import get_bool_env_var, is_hip, logger
+_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and is_hip()
@@ -1786,12 +1788,21 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+        # A fused shared expert lives in routed slot `num_experts`, so the
+        # mapping has to cover one more expert than the config declares.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +24/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39928 - [Qwen4-Exp] Build the offloaded PLE table on the meta device so --ple-offload-embedding never materialises it on the accelerator

- Link: https://github.com/sgl-project/sglang/pull/39928
- Status/date: merged / 2026-09-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `e97614d10c8e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +74/-18, 136 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +26/-18 (44 lines); hunks: -508,20 +508,32 @@ def __init__(; -771,6 +783,8 @@ class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):; symbols: __init__, _splitmix64, Qwen4ExpPinnedHostEmbedding, touching `__init__, _splitmix64, Qwen4ExpPinnedHostEmbedding`.
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +26/-18 (44 lines); hunks: -508,20 +508,32 @@ def __init__(; -771,6 +783,8 @@ class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):; symbols: __init__, _splitmix64, Qwen4ExpPinnedHostEmbedding
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -508,20 +508,32 @@ def __init__(
-        self.ngram_embedding = VocabParallelEmbedding(
-            padded_vocab_size,
-            self.head_dim_per_ngram,
-            params_dtype=(
-                torch.float8_e4m3fn
-                if _ple_table_is_fp8(config, quant_config, ngram_prefix)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +26/-18
- Risk and verification: The diff ships test coverage in `test/registered/kernels/ops/embeddings/test_qwen4_ple_offload.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #40501 - [Qwen3.8-Next] Pipeline-parallel serving and PD-prefill MTP for Qwen4-Exp

- Link: https://github.com/sgl-project/sglang/pull/40501
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `6fd98c98b95f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +194/-43, 424 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +75/-16 (91 lines); hunks: -2,7 +2,7; -46,9 +46,13; symbols: Qwen4ExpModel, _build_embed_tokens, __init__, forward, touching `Qwen4ExpModel, _build_embed_tokens, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +75/-16 (91 lines); hunks: -2,7 +2,7; -46,9 +46,13; symbols: Qwen4ExpModel, _build_embed_tokens, __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -2,7 +2,7 @@
-from typing import Any, Iterable, Optional, Set, Tuple
+from typing import Any, Iterable, Optional, Set, Tuple, Union
@@ -46,9 +46,13 @@
-from sglang.srt.layers.utils import get_layer_id
+from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +75/-16
- Risk and verification: The diff ships test coverage in `test/registered/unit/disaggregation/test_disaggregation_wire.py`, `test/registered/unit/server_args/test_server_args.py`, `test/registered/unit/spec/test_eagle_worker_v2_topk1_fastpath.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #39614 - [Qwen4-Exp] Optional fp8 (e4m3) storage for the compressed QSA indexer cache

- Link: https://github.com/sgl-project/sglang/pull/39614
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py`; associated commits `eb9c9ee99d47`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +416/-54, 937 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` modified +11/-0 (11 lines); hunks: -75,6 +75,17 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) ->...; symbols: _qwen4_exp_overrides, touching `_qwen4_exp_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` modified +11/-0 (11 lines); hunks: -75,6 +75,17 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) ->...; symbols: _qwen4_exp_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py
@@ -75,6 +75,17 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) -> dict:
+    if cfg.qsa_indexer_dtype == "fp8_e4m3":
+        # fp8 scoring runs on TileLang fp8 GEMMs, validated on Hopper and Blackwell.
+        platform = get_platform()
+        if not (platform.is_cuda and (platform.is_sm90 or platform.is_sm100)):
+            raise ValueError(
+                "--qsa-indexer-dtype fp8_e4m3 requires a CUDA SM90/SM100 GPU"
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` modified +11/-0
- Risk and verification: The diff ships test coverage in `test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py`, `test/registered/unit/disaggregation/test_disaggregation_wire.py`, `test/registered/unit/test_model_overrides.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42478 - [Refactor] Build the Qwen4 experimental decoders from stage boundaries

- Link: https://github.com/sgl-project/sglang/pull/42478
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py`; associated commits `f07c1a398efd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +857/-307, 1453 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +176/-161 (337 lines); hunks: -26,24 +26,27; -70,6 +73,7; symbols: forward, Qwen4ExpLayerExtensionMixin, _MixStreams, __init__, touching `forward, Qwen4ExpLayerExtensionMixin, _MixStreams`; `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: _residual_ops, unused, _sliced_over_attention_tp, TestQwen4ExpPleRows, touching `_residual_ops, unused, _sliced_over_attention_tp`.
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +176/-161 (337 lines); hunks: -26,24 +26,27; -70,6 +73,7; symbols: forward, Qwen4ExpLayerExtensionMixin, _MixStreams, __init__
  - `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: _residual_ops, unused, _sliced_over_attention_tp, TestQwen4ExpPleRows
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -26,24 +26,27 @@
-    attn_tp_all_gather,
-    get_dp_global_num_tokens,
-    get_global_dp_buffer,
-    get_local_dp_buffer,
-from sglang.srt.layers.layer_boundary import get_attn_tp_context
+from sglang.srt.layers.layer_boundary import (
diff -- test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py
@@ -0,0 +1,64 @@
+"""A Qwen4-exp PLE layer reads its input on full attention rows."""
+import unittest
+from types import SimpleNamespace
+import test_declared_decoder_boundary as fixture
+from sglang.srt.layers.layer_boundary.contracts import BatchVariant
+from sglang.srt.layers.layer_boundary.layout import TokenAxis
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +176/-161
  - tests: `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` added +64/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/layer_boundary/test_gated_residual_ops.py`, `test/registered/unit/layer_boundary/test_moe_output_reduction.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py`, `test/registered/unit/layer_boundary/test_stage_producers_leave_sums.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42175 - [Performance] Optimize Qwen3.8-Flash-Next BF16 decode on Blackwell

- Link: https://github.com/sgl-project/sglang/pull/42175
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `0eb24e7d5b0b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 21 files, +943/-73, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +117/-11 (128 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +117/-11 (128 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +117/-11
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46543 - [Refactor] qwen4: Write QSA top-k and PLE batch breaks into caller-held outputs

- Link: https://github.com/sgl-project/sglang/pull/46543
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `5e420a125867`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +95/-29, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +49/-24 (73 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +49/-24 (73 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +49/-24
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38900 - [Fix] qwen4: Release loader parameter snapshot before quantization post-processing

- Link: https://github.com/sgl-project/sglang/pull/38900
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `ab1464c8d377`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +7/-2, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +7/-2 (9 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +7/-2 (9 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +7/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48689 - [Feat] qwen4-exp: accept HMM devices for the file-backed PLE table

- Link: https://github.com/sgl-project/sglang/pull/48689
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp_ple_table.py`; associated commits `bb874848bb74`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 6 files, +63/-25, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +45/-6 (51 lines); `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +11/-12 (23 lines).
- Code diff details:
  - `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +45/-6 (51 lines)
  - `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +11/-12 (23 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +45/-6
  - runtime: `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +11/-12
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen4_exp_ple_table.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #43032 - [Feat] Qwen3.8-Flash-Next: Avoid padded PLE prefill activations

Merged on 2026-11-10 as [626b95d5](https://github.com/sgl-project/sglang/commit/626b95d503321e01bd145b12b2f82aac43d78fc0). Reviewed the full [824-line diff across five files](https://github.com/sgl-project/sglang/pull/43032/files) (+719/−4).

- **Motivation.** In a batch of unequal-length requests, the previous per-layer embedding (PLE) prefill convolution padded each row to the longest request. The new path consumes the packed activations and records each request’s start and length.
- **Model dispatch.** In `qwen4_exp.py`, `_prepare_ple_batch` carries the packed prefix sums for EXTEND and MIXED. `_use_qwen4_varlen_prefill` checks the fusion switch, platform, mode and tensor metadata. `_short_conv` calls the new op and then executes `return F.silu(conv_output)`.
- **Kernels and state.** `kernels/ops/mamba/__init__.py` registers the op. In `qwen4_short_conv.py`, the convolution reads earlier taps from the request’s saved state or the current packed input. A separate kernel writes the next state and optional radix snapshot, skipping slot zero.
- **Regression coverage.** `test_qwen4_short_conv.py` compares outputs and mutable state with a grouped-convolution reference, including empty requests, tracked offsets and chunking. `test_prefill_cuda_graph_runner_helpers.py` exercises replay with changed request lengths and an empty middle row. The [worked trace](../../../skills/llm-torch-profiler-analysis/examples/qwen4-ple/README.md) follows this PR into the later Qwen4 checkpoint.

### PR #50318 - [Perf] qwen4-exp: gather prefill PLE rows on the host for the file-backed table

- Link: https://github.com/sgl-project/sglang/pull/50318
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/models/qwen4_exp_ple_table.py`; associated commits `5f9e4bb61e00`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +326/-10, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +66/-8 (74 lines); `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +73/-0 (73 lines); `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +63/-2 (65 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +66/-8 (74 lines)
  - `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +73/-0 (73 lines)
  - `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +63/-2 (65 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +66/-8; `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +63/-2
  - tests: `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +73/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen4_exp_ple_table.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #43048 - [Feat] qwen4-exp: Support GR and PLE sequence parallelism

- Link: https://github.com/sgl-project/sglang/pull/43048
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py`; associated commits `e4c3f001d6bc`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 6 files, +458/-51, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +118/-18 (136 lines); `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` modified +137/-1 (138 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +118/-18 (136 lines)
  - `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` modified +137/-1 (138 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +118/-18
  - tests: `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` modified +137/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37570 - [Feat] [NPU] Qwen3.8-Flash-Next: Support graph replay, MTP, and Triton kernels

- Link: https://github.com/sgl-project/sglang/pull/37570
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `eef42710c450`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 14 files, +952/-76, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +45/-20 (65 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +45/-20 (65 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +45/-20
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44447 - [Feat] KVShard: Enable KV cache sharding for Qwen3.8 Flash Next

- Link: https://github.com/sgl-project/sglang/pull/44447
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py`, `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py`; associated commits `09185be8f9d1`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 22 files, +1404/-56, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py` added +260/-0 (260 lines); `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py` added +27/-0 (27 lines); `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +60/-15 (75 lines); `python/sglang/srt/model_executor/pool_configurator.py` modified +9/-3 (12 lines).
- Code diff details:
  - `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py` added +260/-0 (260 lines)
  - `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py` added +27/-0 (27 lines)
  - `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +60/-15 (75 lines)
  - `python/sglang/srt/model_executor/pool_configurator.py` modified +9/-3 (12 lines)
  - `python/sglang/srt/layers/attention/qsa/sparse_attn.py` modified +3/-2 (5 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py` added +260/-0; `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py` added +27/-0
  - runtime: `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +60/-15; `python/sglang/srt/model_executor/pool_configurator.py` modified +9/-3; `python/sglang/srt/layers/attention/qsa/sparse_attn.py` modified +3/-2; `python/sglang/srt/layers/attention/kv_shard_hooks.py` modified +4/-0; `python/sglang/srt/disaggregation/common/conn.py` modified +60/-9; `python/sglang/srt/disaggregation/mooncake/conn.py` modified +51/-8
- Risk and verification: The selected diff files include tests in `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py`, `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48249 - [Perf] qwen4: pin the offloaded PLE table at its exact size

- Link: https://github.com/sgl-project/sglang/pull/48249
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp_ple_table.py`; associated commits `f29cc397a29a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +84/-8, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +23/-1 (24 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +23/-1 (24 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +23/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen4_exp_ple_table.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46248 - [Feat] hicache: Add unified Engram store and support Qwen4-Exp

- Link: https://github.com/sgl-project/sglang/pull/46248
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `dd87c5fd0b19`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 11 files, +779/-2, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +8/-2 (10 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +8/-2 (10 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +8/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48648 - [Perf] [AMD] Qwen4-Exp/HC: Fuse decode-sized hyper-connection norm and inject into FlyDSL mix

- Link: https://github.com/sgl-project/sglang/pull/48648
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `84d6cf2b22fa`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 7 files, +813/-27, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +20/-19 (39 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +20/-19 (39 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +20/-19
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51216 - [Fix] qwen4: Align fused verify state rows with PP commit

- Link: https://github.com/sgl-project/sglang/pull/51216
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `faa190e24a93`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +371/-49, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +40/-45 (85 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +40/-45 (85 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +40/-45
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50024 - [Perf] [AMD] Qwen3.8-Flash-Next: Pack the FP8 GDN input projections on ROCm

- Link: https://github.com/sgl-project/sglang/pull/50024
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen4_exp.py`; associated commits `37c6b4cf167b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +50/-13, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen4_exp.py` modified +5/-0 (5 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen4_exp.py` modified +5/-0 (5 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55674 - [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp

- Status/date: merged / 2026-12-07T22:34:16Z

Public dense and MoE checkpoint types use different architecture names from the experimental runtime. Normalize architecture and nested text/vision configuration on a copy, retain the source model type, and clear absent experts for dense checkpoints. The config regression checks both aliases; layernorm sequence parallelism is rejected for dense variants.

`normalized = copy.deepcopy(config_dict)` · [Changed source: `python/sglang/srt/configs/qwen4_exp.py`](https://github.com/sgl-project/sglang/blob/16f6c2486550c81cb373efd13c5e02c74035cb1f/python/sglang/srt/configs/qwen4_exp.py) · [Full patch, 383 lines, 6 files, +232/−10](https://github.com/sgl-project/sglang/pull/55674/files)

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
