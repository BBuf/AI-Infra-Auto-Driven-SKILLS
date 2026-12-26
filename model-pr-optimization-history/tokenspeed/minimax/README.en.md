# TokenSpeed MiniMax M2/M3 Series Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/recipes/minimax-m3-1.md` | no retained PR matched this path |
| `docs/recipes/minimax-m3.md` | no retained PR matched this path |
| `python/tokenspeed/runtime/configs/minimax_m3_config.py` | [#733](https://github.com/lightseekorg/tokenspeed/pull/733) |
| `python/tokenspeed/runtime/models/minimax_m3.py` | [#733](https://github.com/lightseekorg/tokenspeed/pull/733), [#779](https://github.com/lightseekorg/tokenspeed/pull/779), [#781](https://github.com/lightseekorg/tokenspeed/pull/781), [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986), [#2997](https://github.com/lightseekorg/tokenspeed/pull/2997), [#3022](https://github.com/lightseekorg/tokenspeed/pull/3022), [#3205](https://github.com/lightseekorg/tokenspeed/pull/3205), [#4306](https://github.com/lightseekorg/tokenspeed/pull/4306) |
| `python/tokenspeed/runtime/models/minimax_m3_dspark.py` | [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986) |
| `test/agentic_benchmark/minimax_m3/tokenspeed/agentic_bench.sh` | [#785](https://github.com/lightseekorg/tokenspeed/pull/785) |
| `test/agentic_benchmark/minimax_m3/tokenspeed/collect_outputs.py` | [#785](https://github.com/lightseekorg/tokenspeed/pull/785) |
| `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_ep4.sh` | [#785](https://github.com/lightseekorg/tokenspeed/pull/785) |
| `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_tp4.sh` | [#785](https://github.com/lightseekorg/tokenspeed/pull/785) |
| `test/ci/eval/minimax-m3-nvfp4-dspark-evalscope-aime26.yaml` | no retained PR matched this path |
| `test/ci/eval/minimax-m3-nvfp4-evalscope-aime25.yaml` | [#785](https://github.com/lightseekorg/tokenspeed/pull/785) |
| `test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml` | [#4304](https://github.com/lightseekorg/tokenspeed/pull/4304), [#4898](https://github.com/lightseekorg/tokenspeed/pull/4898) |
| `test/runtime/models/test_minimax_m3.py` | [#733](https://github.com/lightseekorg/tokenspeed/pull/733), [#781](https://github.com/lightseekorg/tokenspeed/pull/781), [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986), [#3205](https://github.com/lightseekorg/tokenspeed/pull/3205), [#4306](https://github.com/lightseekorg/tokenspeed/pull/4306) |
| `test/runtime/test_minimax_m3_fused_qkv_indexer.py` | [#781](https://github.com/lightseekorg/tokenspeed/pull/781), [#4306](https://github.com/lightseekorg/tokenspeed/pull/4306) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/minimax_topk.py` | no retained PR matched this path |
| `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_minimax_mxfp8.py` | [#4306](https://github.com/lightseekorg/tokenspeed/pull/4306) |
| `tokenspeed-kernel/test/ops/moe/test_minimax_biased_grouped_topk.py` | no retained PR matched this path |

## PR Coverage Summary

- Git timeline checked through [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc) on 2026-12-26
- Git-traced PRs: 11
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 11
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-07-21 | [#733](https://github.com/lightseekorg/tokenspeed/pull/733) | merged | feat: add basic MiniMax M3 support | `python/tokenspeed/runtime/models/minimax_m3.py`, `python/tokenspeed/runtime/configs/minimax_m3_config.py`, `test/runtime/models/test_minimax_m3.py` |
| 2026-07-23 | [#779](https://github.com/lightseekorg/tokenspeed/pull/779) | merged | perf(m3): optimize MiniMax M3 MoE and MSA | `python/tokenspeed/runtime/models/minimax_m3.py` |
| 2026-07-23 | [#781](https://github.com/lightseekorg/tokenspeed/pull/781) | merged | perf(m3): optimize MiniMax M3 attention module | `python/tokenspeed/runtime/models/minimax_m3.py`, `test/runtime/models/test_minimax_m3.py`, `test/runtime/test_minimax_m3_fused_qkv_indexer.py` |
| 2026-07-24 | [#785](https://github.com/lightseekorg/tokenspeed/pull/785) | merged | test(m3): enable MiniMax-M3 CI (replacing M2.7) and add agentic benchmark | `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_tp4.sh`, `test/agentic_benchmark/minimax_m3/tokenspeed/agentic_bench.sh` |
| 2026-11-04 | [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986) | merged | refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP | `python/tokenspeed/runtime/models/minimax_m3.py`, `python/tokenspeed/runtime/models/minimax_m3_dspark.py`, `test/runtime/models/test_minimax_m3.py` |
| 2026-11-04 | [#2997](https://github.com/lightseekorg/tokenspeed/pull/2997) | merged | refactor(moe): share one MoE block forward across DSV3, GLM-5.3-Flash and MiniMax-M3 | `python/tokenspeed/runtime/models/minimax_m3.py` |
| 2026-11-05 | [#3022](https://github.com/lightseekorg/tokenspeed/pull/3022) | merged | refactor(models): run MiniMax-M3's final norm on CommManager | `python/tokenspeed/runtime/models/minimax_m3.py` |
| 2026-11-09 | [#3205](https://github.com/lightseekorg/tokenspeed/pull/3205) | merged | refactor(models): run MiniMax-M3 on the shared decoder layer | `python/tokenspeed/runtime/models/minimax_m3.py`, `test/runtime/models/test_minimax_m3.py` |
| 2026-12-17 | [#4306](https://github.com/lightseekorg/tokenspeed/pull/4306) | merged | feat(minimax): support MiniMax-M3.1-Flash on AMD gfx950 | `test/runtime/models/test_minimax_m3.py`, `python/tokenspeed/runtime/models/minimax_m3.py`, `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_minimax_mxfp8.py` |
| 2026-12-18 | [#4304](https://github.com/lightseekorg/tokenspeed/pull/4304) | merged | ci: add MiniMax AMD accuracy and performance gates | `test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml` |
| 2026-12-18 | [#4898](https://github.com/lightseekorg/tokenspeed/pull/4898) | merged | ci(amd): run the MiniMax-M3.1 GSM8K eval at TP4 only and drop its perf gate | `test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml` |

## Per-PR Diff Audit Cards

### PR #733 - feat: add basic MiniMax M3 support

- Link: https://github.com/lightseekorg/tokenspeed/pull/733
- Status/date: merged / 2026-07-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/minimax_m3_config.py`, `python/tokenspeed/runtime/models/minimax_m3.py`, `test/runtime/models/test_minimax_m3.py`; associated commits `c73daee9f957`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +5150/-27, 5629 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/minimax_m3.py` added +1403/-0 (1403 lines); hunks: -0,0 +1,1403; symbols: MiniMaxM3MLP, __init__, forward, MiniMaxM3SparseMoeBlock, touching `MiniMaxM3MLP, __init__, forward`; `python/tokenspeed/runtime/configs/minimax_m3_config.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: MiniMaxM3VisionConfig, __init__, MiniMaxM3Config, touching `MiniMaxM3VisionConfig, __init__, MiniMaxM3Config`; `test/runtime/models/test_minimax_m3.py` added +226/-0 (226 lines); hunks: -0,0 +1,226; symbols: _tiny_config, _mxfp8_config, _tp4_mapping, _build_model, touching `_tiny_config, _mxfp8_config, _tp4_mapping`.
- Code diff details:
  - `python/tokenspeed/runtime/models/minimax_m3.py` added +1403/-0 (1403 lines); hunks: -0,0 +1,1403; symbols: MiniMaxM3MLP, __init__, forward, MiniMaxM3SparseMoeBlock
  - `python/tokenspeed/runtime/configs/minimax_m3_config.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: MiniMaxM3VisionConfig, __init__, MiniMaxM3Config
  - `test/runtime/models/test_minimax_m3.py` added +226/-0 (226 lines); hunks: -0,0 +1,226; symbols: _tiny_config, _mxfp8_config, _tp4_mapping, _build_model
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/minimax_m3.py
@@ -0,0 +1,1403 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/configs/minimax_m3_config.py
@@ -0,0 +1,229 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_minimax_m3.py
@@ -0,0 +1,226 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/minimax_m3.py` added +1403/-0; `python/tokenspeed/runtime/configs/minimax_m3_config.py` added +229/-0
  - tests: `test/runtime/models/test_minimax_m3.py` added +226/-0
- Risk and verification: The diff ships test coverage in `test/ci_system/install_deps.sh`, `test/runtime/models/test_minimax_m3.py`, `tokenspeed-kernel/test/ops/test_activation.py`, `tokenspeed-kernel/test/ops/test_attention_msa.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #779 - perf(m3): optimize MiniMax M3 MoE and MSA

- Link: https://github.com/lightseekorg/tokenspeed/pull/779
- Status/date: merged / 2026-07-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/minimax_m3.py`; associated commits `eba72d130727`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +207/-701, 1263 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/minimax_m3.py` modified +88/-20 (108 lines); hunks: -27,7 +27,10; -39,6 +42,7; symbols: forward, MiniMaxM3SparseMoeBlock, __init__, touching `forward, MiniMaxM3SparseMoeBlock, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/minimax_m3.py` modified +88/-20 (108 lines); hunks: -27,7 +27,10; -39,6 +42,7; symbols: forward, MiniMaxM3SparseMoeBlock, __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/minimax_m3.py
@@ -27,7 +27,10 @@
+from tokenspeed_kernel.ops.gemm.cuda import dsv3_router_gemm
+from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
+from tokenspeed_kernel.platform import current_platform
@@ -39,6 +42,7 @@
+from tokenspeed.runtime.execution.cuda_graph_wrapper import get_is_capture_mode
@@ -76,8 +80,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/minimax_m3.py` modified +88/-20
- Risk and verification: The diff ships test coverage in `tokenspeed-kernel/test/thirdparty/test_cuda.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #781 - perf(m3): optimize MiniMax M3 attention module

- Link: https://github.com/lightseekorg/tokenspeed/pull/781
- Status/date: merged / 2026-07-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/minimax_m3.py`, `test/runtime/models/test_minimax_m3.py`, `test/runtime/test_minimax_m3_fused_qkv_indexer.py`; associated commits `6da4cf59eee1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1720/-81, 2344 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/minimax_m3.py` modified +324/-56 (380 lines); hunks: -31,6 +31,9; -41,6 +44,7; symbols: forward, MinimaxM3QKVParallelLinearWithIndexer, __init__, _get_shard_offset_mapping, touching `forward, MinimaxM3QKVParallelLinearWithIndexer, __init__`; `test/runtime/models/test_minimax_m3.py` modified +6/-3 (9 lines); hunks: -295,14 +295,17 @@ def test_minimax_m3_mixed_precision_quant_dispatch(; symbols: test_minimax_m3_mixed_precision_quant_dispatch, touching `test_minimax_m3_mixed_precision_quant_dispatch`; `test/runtime/test_minimax_m3_fused_qkv_indexer.py` added +218/-0 (218 lines); hunks: -0,0 +1,218; symbols: _build, _ref_weights, test_output_sizes_layout, test_forward_matches_independent_projections_tp1, touching `_build, _ref_weights, test_output_sizes_layout`.
- Code diff details:
  - `python/tokenspeed/runtime/models/minimax_m3.py` modified +324/-56 (380 lines); hunks: -31,6 +31,9; -41,6 +44,7; symbols: forward, MinimaxM3QKVParallelLinearWithIndexer, __init__, _get_shard_offset_mapping
  - `test/runtime/models/test_minimax_m3.py` modified +6/-3 (9 lines); hunks: -295,14 +295,17 @@ def test_minimax_m3_mixed_precision_quant_dispatch(; symbols: test_minimax_m3_mixed_precision_quant_dispatch
  - `test/runtime/test_minimax_m3_fused_qkv_indexer.py` added +218/-0 (218 lines); hunks: -0,0 +1,218; symbols: _build, _ref_weights, test_output_sizes_layout, test_forward_matches_independent_projections_tp1
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/minimax_m3.py
@@ -31,6 +31,9 @@
+from tokenspeed_kernel.thirdparty.cuda.minimax_m3_fused import (
+    fused_qknorm_rope_kv_insert,
+)
@@ -41,6 +44,7 @@
+from tokenspeed.runtime.distributed.utils import divide
@@ -62,6 +66,10 @@
diff -- test/runtime/models/test_minimax_m3.py
@@ -295,14 +295,17 @@ def test_minimax_m3_mixed_precision_quant_dispatch(
+    from tokenspeed.runtime.models.minimax_m3 import (
+        MinimaxM3QKVParallelLinearWithIndexer,
+    )
+    # Sparse layers fuse q/k/v/index_q/index_k into one projection; its MXFP8
+    # dispatch confirms the index members resolved to MXFP8 via the qkv unfuse.
+    assert isinstance(attn.qkv_proj, MinimaxM3QKVParallelLinearWithIndexer)
diff -- test/runtime/test_minimax_m3_fused_qkv_indexer.py
@@ -0,0 +1,218 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/minimax_m3.py` modified +324/-56
  - tests: `test/runtime/models/test_minimax_m3.py` modified +6/-3; `test/runtime/test_minimax_m3_fused_qkv_indexer.py` added +218/-0
- Risk and verification: The diff ships test coverage in `test/runtime/models/test_minimax_m3.py`, `test/runtime/test_minimax_m3_fused_qkv_indexer.py`, `tokenspeed-kernel/test/ops/test_minimax_m3_fused_qknorm_rope_kv_insert.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #785 - test(m3): enable MiniMax-M3 CI (replacing M2.7) and add agentic benchmark

- Link: https://github.com/lightseekorg/tokenspeed/pull/785
- Status/date: merged / 2026-07-24
- Trace source: `git log --name-only -- <model-files>` found it through `test/agentic_benchmark/minimax_m3/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/minimax_m3/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_tp4.sh`, `test/ci/eval/minimax-m3-nvfp4-evalscope-aime25.yaml`; associated commits `0064dfefdf07`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +308/-25, 384 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_ep4.sh` added +30/-0 (30 lines); hunks: -0,0 +1,30; `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_tp4.sh` added +30/-0 (30 lines); hunks: -0,0 +1,30; `test/agentic_benchmark/minimax_m3/tokenspeed/agentic_bench.sh` added +140/-0 (140 lines); hunks: -0,0 +1,140; `test/agentic_benchmark/minimax_m3/tokenspeed/collect_outputs.py` added +82/-0 (82 lines); hunks: -0,0 +1,82; symbols: num_gpus_from_config, collect, main, touching `num_gpus_from_config, collect, main`.
- Code diff details:
  - `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_ep4.sh` added +30/-0 (30 lines); hunks: -0,0 +1,30
  - `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_tp4.sh` added +30/-0 (30 lines); hunks: -0,0 +1,30
  - `test/agentic_benchmark/minimax_m3/tokenspeed/agentic_bench.sh` added +140/-0 (140 lines); hunks: -0,0 +1,140
  - `test/agentic_benchmark/minimax_m3/tokenspeed/collect_outputs.py` added +82/-0 (82 lines); hunks: -0,0 +1,82; symbols: num_gpus_from_config, collect, main
  - `test/ci/eval/minimax-m3-nvfp4-evalscope-aime25.yaml` renamed +26/-14 (40 lines); hunks: -1,30 +1,39; -36,15 +45,18 @@ server:
- Key code excerpts:

```diff
diff -- test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_ep4.sh
@@ -0,0 +1,30 @@
+#!/usr/bin/bash
+set -euo pipefail
+exec ts serve \
+    --model nvidia/MiniMax-M3-NVFP4 \
+    --attn-tp-size 4 \
+    --ep-size 4 \
diff -- test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_tp4.sh
@@ -0,0 +1,30 @@
+#!/usr/bin/bash
+set -euo pipefail
+exec ts serve \
+    --model nvidia/MiniMax-M3-NVFP4 \
+    --attn-tp-size 4 \
+    --moe-tp-size 4 \
diff -- test/agentic_benchmark/minimax_m3/tokenspeed/agentic_bench.sh
@@ -0,0 +1,140 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_ep4.sh` added +30/-0; `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_tp4.sh` added +30/-0; `test/agentic_benchmark/minimax_m3/tokenspeed/agentic_bench.sh` added +140/-0; `test/agentic_benchmark/minimax_m3/tokenspeed/collect_outputs.py` added +82/-0; `test/ci/eval/minimax-m3-nvfp4-evalscope-aime25.yaml` renamed +26/-14
- Risk and verification: The diff ships test coverage in `test/agentic_benchmark/minimax_m3/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/minimax_m3/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/minimax_m3/tokenspeed/configs/attn_tp4_moe_tp4.sh`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2986 - refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP

- Link: https://github.com/lightseekorg/tokenspeed/pull/2986
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/minimax_m3.py`, `python/tokenspeed/runtime/models/minimax_m3_dspark.py`, `test/runtime/models/test_minimax_m3.py`; associated commits `17f57c78a666`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +197/-270, 828 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/minimax_m3.py` modified +19/-70 (89 lines); hunks: -27,7 +27,6; -44,17 +43,18; symbols: MiniMaxM3MLP, __init__, forward, MiniMaxM3SparseMoeBlock, touching `MiniMaxM3MLP, __init__, forward`; `python/tokenspeed/runtime/models/minimax_m3_dspark.py` modified +10/-4 (14 lines); hunks: -36,8 +36,10; -47,7 +49,6; symbols: __init__, touching `__init__`; `test/runtime/models/test_minimax_m3.py` modified +2/-2 (4 lines); hunks: -14,9 +14,9; -234,7 +234,7 @@ def meta_moe_plan(weight_dtype, **kwargs):; symbols: meta_moe_plan, touching `meta_moe_plan`.
- Code diff details:
  - `python/tokenspeed/runtime/models/minimax_m3.py` modified +19/-70 (89 lines); hunks: -27,7 +27,6; -44,17 +43,18; symbols: MiniMaxM3MLP, __init__, forward, MiniMaxM3SparseMoeBlock
  - `python/tokenspeed/runtime/models/minimax_m3_dspark.py` modified +10/-4 (14 lines); hunks: -36,8 +36,10; -47,7 +49,6; symbols: __init__
  - `test/runtime/models/test_minimax_m3.py` modified +2/-2 (4 lines); hunks: -14,9 +14,9; -234,7 +234,7 @@ def meta_moe_plan(weight_dtype, **kwargs):; symbols: meta_moe_plan
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/minimax_m3.py
@@ -27,7 +27,6 @@
-from tokenspeed_kernel.ops.activation.triton import swiglu_oai
@@ -44,17 +43,18 @@
+from tokenspeed.runtime.layers.activation import SwigluOAI
-    MergedColumnParallelLinear,
+from tokenspeed.runtime.layers.mlp import GatedMLP
@@ -93,67 +93,6 @@
diff -- python/tokenspeed/runtime/models/minimax_m3_dspark.py
@@ -36,8 +36,10 @@
+from tokenspeed.runtime.layers.activation import SwigluOAI
+from tokenspeed.runtime.layers.mlp import GatedMLP
@@ -47,7 +49,6 @@
-from tokenspeed.runtime.models.minimax_m3 import MiniMaxM3MLP
@@ -146,10 +147,15 @@ def __init__(
-        self.mlp = MiniMaxM3MLP(
diff -- test/runtime/models/test_minimax_m3.py
@@ -14,9 +14,9 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/minimax_m3.py` modified +19/-70; `python/tokenspeed/runtime/models/minimax_m3_dspark.py` modified +10/-4
  - tests: `test/runtime/models/test_minimax_m3.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_minimax_m3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2997 - refactor(moe): share one MoE block forward across DSV3, GLM-5.3-Flash and MiniMax-M3

- Link: https://github.com/lightseekorg/tokenspeed/pull/2997
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/minimax_m3.py`; associated commits `0158b47b8e80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +381/-185, 804 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/minimax_m3.py` modified +32/-76 (108 lines); hunks: -29,7 +29,6; -42,7 +41,6; symbols: MiniMaxM3SparseMoeBlock, __init__, touching `MiniMaxM3SparseMoeBlock, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/minimax_m3.py` modified +32/-76 (108 lines); hunks: -29,7 +29,6; -42,7 +41,6; symbols: MiniMaxM3SparseMoeBlock, __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/minimax_m3.py
@@ -29,7 +29,6 @@
-from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
@@ -42,7 +41,6 @@
-from tokenspeed.runtime.execution.forward_step import get_is_capture_mode
@@ -59,6 +57,7 @@
+from tokenspeed.runtime.layers.moe.block import MoEBlock, MoEBlockFusion
@@ -88,12 +87,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/minimax_m3.py` modified +32/-76
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/minimax_m3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3022 - refactor(models): run MiniMax-M3's final norm on CommManager

- Link: https://github.com/lightseekorg/tokenspeed/pull/3022
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/minimax_m3.py`; associated commits `43219f393ee5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +30/-51, 170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/minimax_m3.py` modified +3/-30 (33 lines); hunks: -75,8 +75,6; -585,7 +583,6 @@ def __init__(; symbols: __init__, forward, MiniMaxM3SparseForCausalLM, touching `__init__, forward, MiniMaxM3SparseForCausalLM`.
- Code diff details:
  - `python/tokenspeed/runtime/models/minimax_m3.py` modified +3/-30 (33 lines); hunks: -75,8 +75,6; -585,7 +583,6 @@ def __init__(; symbols: __init__, forward, MiniMaxM3SparseForCausalLM
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/minimax_m3.py
@@ -75,8 +75,6 @@
-from tokenspeed.runtime.models.base.comm_ops import FinalNormOp
-from tokenspeed.runtime.models.base.placement import ParallelGroup
@@ -585,7 +583,6 @@ def __init__(
-        self.is_final_layer = layer_id == config.num_hidden_layers - 1
@@ -672,18 +669,9 @@ def forward(
-        # In all-reduce mode the model's FinalNormOp reduces the last layer's
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/minimax_m3.py` modified +3/-30
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/minimax_m3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3205 - refactor(models): run MiniMax-M3 on the shared decoder layer

- Link: https://github.com/lightseekorg/tokenspeed/pull/3205
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/minimax_m3.py`, `test/runtime/models/test_minimax_m3.py`; associated commits `1d4d48ab4ead`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +74/-86, 220 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/minimax_m3.py` modified +50/-85 (135 lines); hunks: -37,7 +37,6; -74,7 +73,11; symbols: forward, MiniMaxM3DecoderLayer, __init__, touching `forward, MiniMaxM3DecoderLayer, __init__`; `test/runtime/models/test_minimax_m3.py` modified +24/-1 (25 lines); hunks: -112,6 +112,7 @@ def _build_model(; -124,7 +125,7 @@ def _build_model(; symbols: _build_model, meta_moe_plan, test_minimax_m3_layers_open_on_the_previous_layers_layout, _mixed_precision_config, touching `_build_model, meta_moe_plan, test_minimax_m3_layers_open_on_the_previous_layers_layout`.
- Code diff details:
  - `python/tokenspeed/runtime/models/minimax_m3.py` modified +50/-85 (135 lines); hunks: -37,7 +37,6; -74,7 +73,11; symbols: forward, MiniMaxM3DecoderLayer, __init__
  - `test/runtime/models/test_minimax_m3.py` modified +24/-1 (25 lines); hunks: -112,6 +112,7 @@ def _build_model(; -124,7 +125,7 @@ def _build_model(; symbols: _build_model, meta_moe_plan, test_minimax_m3_layers_open_on_the_previous_layers_layout, _mixed_precision_config
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/minimax_m3.py
@@ -37,7 +37,6 @@
-from tokenspeed.runtime.distributed.comm_manager import CommManager
@@ -74,7 +73,11 @@
-from tokenspeed.runtime.models.base import BaseCausalLM, BaseTransformerModel
+from tokenspeed.runtime.models.base import (
+    BaseCausalLM,
+    BaseDecoderLayer,
diff -- test/runtime/models/test_minimax_m3.py
@@ -112,6 +112,7 @@ def _build_model(
+    config: MiniMaxM3Config | None = None,
@@ -124,7 +125,7 @@ def _build_model(
-                _tiny_config(),
+                _tiny_config() if config is None else config,
@@ -259,6 +260,28 @@ def meta_moe_plan(weight_dtype, **kwargs):
+def test_minimax_m3_layers_open_on_the_previous_layers_layout(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/minimax_m3.py` modified +50/-85
  - tests: `test/runtime/models/test_minimax_m3.py` modified +24/-1
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_minimax_m3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4306 - feat(minimax): support MiniMax-M3.1-Flash on AMD gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/4306
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/minimax_m3.py`, `test/runtime/models/test_minimax_m3.py`, `test/runtime/test_minimax_m3_fused_qkv_indexer.py`, `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_minimax_mxfp8.py`; associated commits `43647b742885`
- Generated inventory (not a manual audit): GitHub files API, 15 files, +1655/-15, 1803 patch lines available.

- `test/runtime/models/test_minimax_m3.py` modified +163/-2 (165 lines); hunks: -1,12 +1,22; -399,6 +409,11 @@ def _mixed_precision_config() -> "ModelOptMixedConfig":; symbols: _mixed_precision_config, test_minimax_m3_mixed_precision_quant_dispatch, test_minimax_m3_language_only_keeps_vision_modules_disabled, test_minimax_m3_mxfp8_nvfp4_quant_dispatch_and_expert_names
- `python/tokenspeed/runtime/models/minimax_m3.py` modified +7/-6 (13 lines); hunks: -405,12 +405,13 @@ def __init__(; symbols: __init__
- `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_minimax_mxfp8.py` added +515/-0 (515 lines); hunks: -0,0 +1,515; symbols: SwiGLU, ExpertBank, __init__, _decode
- `test/runtime/test_minimax_m3_fused_qkv_indexer.py` modified +10/-2 (12 lines); hunks: -11,10 +11,18; -84,9 +92,9 @@ def test_forward_matches_independent_projections_tp1():; symbols: test_forward_matches_independent_projections_tp1, test_sharding_across_ranks

```diff
diff -- test/runtime/models/test_minimax_m3.py
@@ -1,12 +1,22 @@
+import os
+import sys
+from tokenspeed_kernel.platform import ArchVersion, current_platform
+sys.path.insert(
+    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
+)
diff -- python/tokenspeed/runtime/models/minimax_m3.py
@@ -405,12 +405,13 @@ def __init__(
-        if mapping.attn.tp_size > total_index_heads:
-            raise ValueError(
-                f"TP={mapping.attn.tp_size} exceeds {total_index_heads} index "
-                "heads; index-head replication is not supported."
-            )
-        self.num_index_heads = total_index_heads // mapping.attn.tp_size
diff -- tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_minimax_mxfp8.py
@@ -0,0 +1,515 @@
```

### PR #4304 - ci: add MiniMax AMD accuracy and performance gates

- Link: https://github.com/lightseekorg/tokenspeed/pull/4304
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml`; associated commits `6aaa51f424cc`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +217/-1, 258 patch lines available.

- `test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml` added +71/-0 (71 lines); hunks: -0,0 +1,71

```diff
diff -- test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml
@@ -0,0 +1,71 @@
+api_version: ci.tokenspeed.io/v1
+name: eval-minimax-m3.1-mxfp8-nvfp4-gsm8k-amd
+type: eval
+workflow_stage: model-test
+# Keep the full TP4/TP8 evaluation off pull-request CI.
+triggers:
```

### PR #4898 - ci(amd): run the MiniMax-M3.1 GSM8K eval at TP4 only and drop its perf gate

- Link: https://github.com/lightseekorg/tokenspeed/pull/4898
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml`; associated commits `b439b237ea92`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +16/-148, 215 patch lines available.

- `test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml` modified +3/-9 (12 lines); hunks: -2,7 +2,7 @@ api_version: ci.tokenspeed.io/v1; -12,12 +12,6 @@ model_sources:

```diff
diff -- test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml
@@ -2,7 +2,7 @@ api_version: ci.tokenspeed.io/v1
-# Keep the full TP4/TP8 evaluation off pull-request CI.
+# Keep the full TP4 evaluation off pull-request CI.
@@ -12,12 +12,6 @@ model_sources:
-    - amd-mi350-8gpu
-  env:
-    amd-mi350-4gpu:
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
