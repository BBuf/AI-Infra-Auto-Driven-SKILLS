# SGLang ERNIE 5.5 Flash Model PR Optimization History

## Packed FP8 sparse MLA depends on the wheel interface

[ERNIE 5.5 Flash PR #49399](https://github.com/sgl-project/sglang/pull/49399) merged on 2026-11-09 UTC. Reviewed all 24 diff lines in `layers/attention/ernie55_backend.py` (one file, +4/−2).

Moving FlashMLA out of the vendored CUDA package left two lazy imports pointing at a removed module. Both the decode call and its scheduler metadata now go through the wheel adapter, for example `from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata`. On the packed FP8 path the caller also passes an attention sink, pads heads when necessary and restores the requested number of output heads. A test that only executes BF16 KV can miss the import failure. Exercise a packed-FP8 forward and metadata construction on the intended CUDA architecture; the PR adds no test and reports no GPU accuracy run. [Backend](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/layers/attention/ernie55_backend.py#L207-L276) · [FlashMLA adapter](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/kernels/ops/attention/flash_mla_interface.py)

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` | [#48546](https://github.com/sgl-project/sglang/pull/48546), [#52626](https://github.com/sgl-project/sglang/pull/52626), [#52754](https://github.com/sgl-project/sglang/pull/52754), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938) |
| `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` | [#48546](https://github.com/sgl-project/sglang/pull/48546), [#50671](https://github.com/sgl-project/sglang/pull/50671), [#52626](https://github.com/sgl-project/sglang/pull/52626), [#52754](https://github.com/sgl-project/sglang/pull/52754), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json` | [#52754](https://github.com/sgl-project/sglang/pull/52754) |
| `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` | [#52754](https://github.com/sgl-project/sglang/pull/52754) |
| `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` | [#52626](https://github.com/sgl-project/sglang/pull/52626), [#52754](https://github.com/sgl-project/sglang/pull/52754) |
| `python/sglang/srt/arg_groups/model_overrides/ernie55.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#51236](https://github.com/sgl-project/sglang/pull/51236) |
| `python/sglang/srt/configs/ernie55.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#51236](https://github.com/sgl-project/sglang/pull/51236) |
| `python/sglang/srt/entrypoints/openai/serving_ernie55.py` | [#51236](https://github.com/sgl-project/sglang/pull/51236) |
| `python/sglang/srt/function_call/ernie55_detector.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#54032](https://github.com/sgl-project/sglang/pull/54032), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py` | [#56208](https://github.com/sgl-project/sglang/pull/56208) |
| `python/sglang/srt/layers/attention/ernie55_backend.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#48891](https://github.com/sgl-project/sglang/pull/48891), [#49399](https://github.com/sgl-project/sglang/pull/49399), [#51672](https://github.com/sgl-project/sglang/pull/51672), [#52590](https://github.com/sgl-project/sglang/pull/52590), [#61405](https://github.com/sgl-project/sglang/pull/61405) |
| `python/sglang/srt/mem_cache/ernie55_memory_pool.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547) |
| `python/sglang/srt/models/ernie55.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#48947](https://github.com/sgl-project/sglang/pull/48947), [#49093](https://github.com/sgl-project/sglang/pull/49093), [#51236](https://github.com/sgl-project/sglang/pull/51236), [#52590](https://github.com/sgl-project/sglang/pull/52590), [#55054](https://github.com/sgl-project/sglang/pull/55054), [#56208](https://github.com/sgl-project/sglang/pull/56208), [#57103](https://github.com/sgl-project/sglang/pull/57103) |
| `python/sglang/srt/models/ernie55_dspark.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#49093](https://github.com/sgl-project/sglang/pull/49093), [#51236](https://github.com/sgl-project/sglang/pull/51236), [#52593](https://github.com/sgl-project/sglang/pull/52593), [#56208](https://github.com/sgl-project/sglang/pull/56208), [#57103](https://github.com/sgl-project/sglang/pull/57103) |
| `python/sglang/srt/models/ernie55_nextn.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#49093](https://github.com/sgl-project/sglang/pull/49093) |
| `test/registered/e2e/models/test_ernie55_flash.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547) |
| `test/registered/unit/function_call/test_ernie55_detector.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#53957](https://github.com/sgl-project/sglang/pull/53957), [#53964](https://github.com/sgl-project/sglang/pull/53964) |
| `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py` | [#52590](https://github.com/sgl-project/sglang/pull/52590) |
| `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#53957](https://github.com/sgl-project/sglang/pull/53957), [#53964](https://github.com/sgl-project/sglang/pull/53964) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 24
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 24
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-11-05 | [#48546](https://github.com/sgl-project/sglang/pull/48546) | merged | [Doc] cookbook: Add ERNIE-5.5-Flash deployment recipes | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` |
| 2026-11-06 | [#48547](https://github.com/sgl-project/sglang/pull/48547) | merged | [Feat] model: Support ERNIE 5.5 Flash | `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/function_call/ernie55_detector.py`, `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-11-07 | [#49093](https://github.com/sgl-project/sglang/pull/49093) | merged | [Fix] ernie55: Import layer helpers from their current modules | `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_nextn.py`, `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-11-09 | [#49399](https://github.com/sgl-project/sglang/pull/49399) | merged | [Fix] ernie55: Import FlashMLA from the sgl-flash-mla wheel | `python/sglang/srt/layers/attention/ernie55_backend.py` |
| 2026-11-11 | [#48891](https://github.com/sgl-project/sglang/pull/48891) | merged | [Perf] [SM100] attention: optimize sparse MLA prefill for small heads | `python/sglang/srt/layers/attention/ernie55_backend.py` |
| 2026-11-12 | [#48947](https://github.com/sgl-project/sglang/pull/48947) | merged | [Perf] layernorm_sp: Add --layernorm-sp-min-tokens to run small extend passes replicated | `python/sglang/srt/models/ernie55.py` |
| 2026-11-16 | [#50671](https://github.com/sgl-project/sglang/pull/50671) | merged | [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `python/sglang/srt/entrypoints/grpc_server.py`, `python/sglang/srt/entrypoints/openai/protocol.py` |
| 2026-11-24 | [#52626](https://github.com/sgl-project/sglang/pull/52626) | merged | [Doc] cookbook: Update ERNIE 5.5 Flash for the Preview release | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` |
| 2026-11-24 | [#52754](https://github.com/sgl-project/sglang/pull/52754) | merged | [Doc] cookbook: Point the ERNIE 5.5 Flash recipes at the Preview ckpt | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` |
| 2026-11-30 | [#53964](https://github.com/sgl-project/sglang/pull/53964) | merged | [Test] unit: Trim the per-commit CPU unit suite to high-signal tests | `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` |
| 2026-11-30 | [#51236](https://github.com/sgl-project/sglang/pull/51236) | merged | [Feat] ernie55: Serve the Python chat template, FP4 MegaMoE and DSpark FP8 draft | `python/sglang/srt/entrypoints/openai/serving_ernie55.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-12-01 | [#54032](https://github.com/sgl-project/sglang/pull/54032) | merged | [Refactor] runtime: Deduplicate tool schema parsing and diffusion weight replies | `python/sglang/srt/function_call/ernie55_detector.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` |
| 2026-12-03 | [#55054](https://github.com/sgl-project/sglang/pull/55054) | merged | [Refactor] moe: Retire the draft MoE swap contexts and read per-model values in a model scope | `python/sglang/srt/models/ernie55.py` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` |
| 2026-12-10 | [#52593](https://github.com/sgl-project/sglang/pull/52593) | merged | [Feat] models: Support Ling-3.2 VLM with native MTP and DSpark | `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-12-10 | [#52590](https://github.com/sgl-project/sglang/pull/52590) | merged | [Feat] ernie55: Add FlashIndexer head selection and a HALOps prefill indexer top-k | `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/layers/attention/ernie55_backend.py` |
| 2026-12-10 | [#57103](https://github.com/sgl-project/sglang/pull/57103) | merged | [Perf] dsa: Build the FlashIndexer gate at construction so HALOps warms up once | `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-12-11 | [#56208](https://github.com/sgl-project/sglang/pull/56208) | merged | [Feat] ernie55: Add NVIDIA megakernel low-latency decode binding | `test/registered/unit/models/test_ernie55_low_latency_binding.py`, `python/sglang/srt/models/ernie55_dspark.py`, `python/sglang/srt/models/ernie55.py` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` |
| 2026-12-17 | [#58989](https://github.com/sgl-project/sglang/pull/58989) | merged | [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` |
| 2026-12-20 | [#51672](https://github.com/sgl-project/sglang/pull/51672) | merged | [Feat] Hy4: Add model and DFly speculative decoding support | `python/sglang/srt/layers/attention/ernie55_backend.py` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/function_call/ernie55_detector.py` |
| 2026-12-25 | [#61405](https://github.com/sgl-project/sglang/pull/61405) | merged | [Fix] attention: Accept layer_id in Ernie5_5MlaAttnBackend._forward_flashmla_sparse | `python/sglang/srt/layers/attention/ernie55_backend.py` |

## Per-PR Diff Audit Cards

### PR #48546 - [Doc] cookbook: Add ERNIE-5.5-Flash deployment recipes

- Link: https://github.com/sgl-project/sglang/pull/48546
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`, `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`; associated commits `e3b64bf2a13a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +616/-10, 682 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` added +333/-0 (333 lines); hunks: -0,0 +1,333; `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` added +232/-0 (232 lines); hunks: -0,0 +1,232.
- Code diff details:
  - `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` added +333/-0 (333 lines); hunks: -0,0 +1,333
  - `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` added +232/-0 (232 lines); hunks: -0,0 +1,232
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx
@@ -0,0 +1,333 @@
+// ERNIE-5.5-Flash cookbook config, consumed by _deployment.jsx and _playground.jsx.
+// FP8 (UE8M0 block scales) and BF16 checkpoints. Each cell uses the fewest GPUs that
+// leave room for the KV cache, with SGLang's defaults otherwise. Every single-node FP8
+// cell is verified; the BF16 cells other than B300 follow from the same memory budget.
+export const config = {
+  modelName: "ERNIE-5.5-Flash",
diff -- docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx
@@ -0,0 +1,232 @@
+---
+title: ERNIE-5.5-Flash
+description: "Deploy ERNIE-5.5-Flash with SGLang — Baidu's 280B-total / 14B-active Mixture-of-Experts model with hybrid HCA + MLA-DSA attention, ECHO speculative decoding and up t
+tag: NEW
+---
+## Deployment
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` added +333/-0; `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` added +232/-0
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #48547 - [Feat] model: Support ERNIE 5.5 Flash

- Link: https://github.com/sgl-project/sglang/pull/48547
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/ernie55.py`, `python/sglang/srt/configs/ernie55.py`, `python/sglang/srt/function_call/ernie55_detector.py`, `python/sglang/srt/layers/attention/ernie55_backend.py`, `python/sglang/srt/mem_cache/ernie55_memory_pool.py` and 11 files; associated commits `ed61eca15fa0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 101 files, +6802/-243, 8824 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/ernie55.py` added +1444/-0 (1444 lines); hunks: -0,0 +1,1444; symbols: check_supported_deployment, _heads_are_split, logits_rows, scatter_rows, touching `check_supported_deployment, _heads_are_split, logits_rows`; `python/sglang/srt/function_call/ernie55_detector.py` added +579/-0 (579 lines); hunks: -0,0 +1,579; symbols: _lookup_json_pointer, resolve_local_refs, extract_types_from_schema, convert_param_value_with_types, touching `_lookup_json_pointer, resolve_local_refs, extract_types_from_schema`; `python/sglang/srt/models/ernie55_dspark.py` added +434/-0 (434 lines); hunks: -0,0 +1,434; symbols: Ernie5_5DSparkAttention, __init__, _compute_q, forward, touching `Ernie5_5DSparkAttention, __init__, _compute_q`; `python/sglang/srt/layers/attention/ernie55_backend.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: inherits, _MlaSubBackendView, __init__, __getattr__, touching `inherits, _MlaSubBackendView, __init__`.
- Code diff details:
  - `python/sglang/srt/models/ernie55.py` added +1444/-0 (1444 lines); hunks: -0,0 +1,1444; symbols: check_supported_deployment, _heads_are_split, logits_rows, scatter_rows
  - `python/sglang/srt/function_call/ernie55_detector.py` added +579/-0 (579 lines); hunks: -0,0 +1,579; symbols: _lookup_json_pointer, resolve_local_refs, extract_types_from_schema, convert_param_value_with_types
  - `python/sglang/srt/models/ernie55_dspark.py` added +434/-0 (434 lines); hunks: -0,0 +1,434; symbols: Ernie5_5DSparkAttention, __init__, _compute_q, forward
  - `python/sglang/srt/layers/attention/ernie55_backend.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: inherits, _MlaSubBackendView, __init__, __getattr__
  - `python/sglang/srt/models/ernie55_nextn.py` added +257/-0 (257 lines); hunks: -0,0 +1,257; symbols: Ernie5_5ModelNextN, __init__, forward, Ernie5_5_MoeForCausalLMNextN
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -0,0 +1,1444 @@
+# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/function_call/ernie55_detector.py
@@ -0,0 +1,579 @@
+# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -0,0 +1,434 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/ernie55.py` added +1444/-0; `python/sglang/srt/function_call/ernie55_detector.py` added +579/-0; `python/sglang/srt/models/ernie55_dspark.py` added +434/-0; `python/sglang/srt/layers/attention/ernie55_backend.py` added +387/-0; `python/sglang/srt/models/ernie55_nextn.py` added +257/-0; `python/sglang/srt/configs/ernie55.py` added +216/-0
  - tests: `test/registered/unit/function_call/test_ernie55_detector.py` added +226/-0; `test/registered/e2e/models/test_ernie55_flash.py` added +45/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/e2e/models/test_ernie55_flash.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49093 - [Fix] ernie55: Import layer helpers from their current modules

- Link: https://github.com/sgl-project/sglang/pull/49093
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`, `python/sglang/srt/models/ernie55_nextn.py`; associated commits `6d1ce5b89483`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +6/-9, 57 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/ernie55.py` modified +3/-7 (10 lines); hunks: -77,6 +77,8; -108,13 +110,7; symbols: check_supported_deployment, touching `check_supported_deployment`; `python/sglang/srt/models/ernie55_nextn.py` modified +2/-1 (3 lines); hunks: -34,6 +34,7; -54,7 +55,7; symbols: Ernie5_5ModelNextN, touching `Ernie5_5ModelNextN`; `python/sglang/srt/models/ernie55_dspark.py` modified +1/-1 (2 lines); hunks: -41,6 +41,7; -66,7 +67,6; symbols: Ernie5_5DSparkAttention, touching `Ernie5_5DSparkAttention`.
- Code diff details:
  - `python/sglang/srt/models/ernie55.py` modified +3/-7 (10 lines); hunks: -77,6 +77,8; -108,13 +110,7; symbols: check_supported_deployment
  - `python/sglang/srt/models/ernie55_nextn.py` modified +2/-1 (3 lines); hunks: -34,6 +34,7; -54,7 +55,7; symbols: Ernie5_5ModelNextN
  - `python/sglang/srt/models/ernie55_dspark.py` modified +1/-1 (2 lines); hunks: -41,6 +41,7; -66,7 +67,6; symbols: Ernie5_5DSparkAttention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -77,6 +77,8 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
+from sglang.srt.layers.utils.layer_list import make_pp_layers
@@ -108,13 +110,7 @@
-from sglang.srt.utils import (
-    BumpAllocator,
-    add_prefix,
diff -- python/sglang/srt/models/ernie55_nextn.py
@@ -34,6 +34,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -54,7 +55,7 @@
-from sglang.srt.utils import BumpAllocator, add_prefix
+from sglang.srt.utils import BumpAllocator
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -41,6 +41,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -66,7 +67,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/ernie55.py` modified +3/-7; `python/sglang/srt/models/ernie55_nextn.py` modified +2/-1; `python/sglang/srt/models/ernie55_dspark.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_nextn.py`, `python/sglang/srt/models/ernie55_dspark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49399 - [Fix] ernie55: Import FlashMLA from the sgl-flash-mla wheel

- Link: https://github.com/sgl-project/sglang/pull/49399
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/ernie55_backend.py`; associated commits `78e6e9fc4dd5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-2, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/attention/ernie55_backend.py` modified +4/-2 (6 lines); hunks: -215,7 +215,9 @@ def _forward_flashmla_sparse(; -252,7 +254,7 @@ def _sched_meta(self, num_rows: int, width: int):; symbols: _forward_flashmla_sparse, _sched_meta, touching `_forward_flashmla_sparse, _sched_meta`.
- Code diff details:
  - `python/sglang/srt/layers/attention/ernie55_backend.py` modified +4/-2 (6 lines); hunks: -215,7 +215,9 @@ def _forward_flashmla_sparse(; -252,7 +254,7 @@ def _sched_meta(self, num_rows: int, width: int):; symbols: _forward_flashmla_sparse, _sched_meta
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -215,7 +215,9 @@ def _forward_flashmla_sparse(
-        from sgl_kernel.flash_mla import flash_mla_with_kvcache
+        from sglang.kernels.ops.attention.flash_mla_interface import (
+            flash_mla_with_kvcache,
+        )
@@ -252,7 +254,7 @@ def _sched_meta(self, num_rows: int, width: int):
-        from sgl_kernel.flash_mla import get_mla_metadata
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/attention/ernie55_backend.py` modified +4/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/ernie55_backend.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48891 - [Perf] [SM100] attention: optimize sparse MLA prefill for small heads

- Link: https://github.com/sgl-project/sglang/pull/48891
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/ernie55_backend.py`; associated commits `163c2424aaae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +199/-15, 282 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/attention/ernie55_backend.py` modified +2/-0 (2 lines); hunks: -168,6 +168,7 @@ def _forward_flashmla_sparse(; -212,6 +213,7 @@ def _forward_flashmla_sparse(; symbols: _forward_flashmla_sparse, touching `_forward_flashmla_sparse`.
- Code diff details:
  - `python/sglang/srt/layers/attention/ernie55_backend.py` modified +2/-0 (2 lines); hunks: -168,6 +168,7 @@ def _forward_flashmla_sparse(; -212,6 +213,7 @@ def _forward_flashmla_sparse(; symbols: _forward_flashmla_sparse
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -168,6 +168,7 @@ def _forward_flashmla_sparse(
+        allow_small_heads: bool = False,
@@ -212,6 +213,7 @@ def _forward_flashmla_sparse(
+                allow_small_heads=allow_small_heads,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/attention/ernie55_backend.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/ernie55_backend.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48947 - [Perf] layernorm_sp: Add --layernorm-sp-min-tokens to run small extend passes replicated

- Link: https://github.com/sgl-project/sglang/pull/48947
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/ernie55.py`; associated commits `a8ff99485354`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +176/-22, 354 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/ernie55.py` modified +1/-1 (2 lines); hunks: -151,7 +151,7 @@ def logits_rows(forward_batch: ForwardBatch) -> Optional[tor...; symbols: logits_rows, touching `logits_rows`.
- Code diff details:
  - `python/sglang/srt/models/ernie55.py` modified +1/-1 (2 lines); hunks: -151,7 +151,7 @@ def logits_rows(forward_batch: ForwardBatch) -> Optional[tor...; symbols: logits_rows
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -151,7 +151,7 @@ def logits_rows(forward_batch: ForwardBatch) -> Optional[torch.Tensor]:
-        or runs_sp(forward_batch.forward_mode)
+        or runs_sp(forward_batch.forward_mode, forward_batch.input_ids.shape[0])
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/ernie55.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/ernie55.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50671 - [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router

- Link: https://github.com/sgl-project/sglang/pull/50671
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`; associated commits `b947a615f62b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 170 files, +2180/-4980, 7906 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +4/-4 (8 lines); hunks: -118,10 +118,10 @@ export const config = {; `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results, touching `_start_sidecar_server, _add_metrics_routes, metrics_handler`; `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest, touching `BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields`; `python/sglang/srt/entrypoints/engine.py` modified +2/-22 (24 lines); hunks: -419,19 +419,7 @@ def get_all_child_pids(self) -> List[int]:; -493,8 +481,6 @@ def generate(; symbols: get_all_child_pids, _resolve_routed_dp_rank, generate, async_generate, touching `get_all_child_pids, _resolve_routed_dp_rank, generate`.
- Code diff details:
  - `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +4/-4 (8 lines); hunks: -118,10 +118,10 @@ export const config = {
  - `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results
  - `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest
  - `python/sglang/srt/entrypoints/engine.py` modified +2/-22 (24 lines); hunks: -419,19 +419,7 @@ def get_all_child_pids(self) -> List[int]:; -493,8 +481,6 @@ def generate(; symbols: get_all_child_pids, _resolve_routed_dp_rank, generate, async_generate
  - `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1 (3 lines); hunks: -10,6 +10,7; -260,7 +261,7 @@ def extract_custom_labels(self, raw_request):; symbols: extract_custom_labels, extract_routing_key, extract_routed_dp_rank_from_header
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx
@@ -118,10 +118,10 @@ export const config = {
-`python3 -m sglang_router.launch_router \\
-  --pd-disaggregation \\
-  --prefill http://<prefill-host>:{{PREFILL_PORT}} \\
-  --decode http://<decode-host>:{{DECODE_PORT}} \\
+`sgl-router \\
+  --model-id {{MODEL_NAME}} \\
diff -- python/sglang/srt/entrypoints/grpc_server.py
@@ -1,271 +0,0 @@
-"""
-Thin gRPC server wrapper — delegates to smg-grpc-servicer package.
-A lightweight HTTP sidecar is started alongside the gRPC server to expose:
-- /metrics (Prometheus, when --enable-metrics is set)
-- /start_profile, /stop_profile (profiling control)
-The sidecar is started on --smg-http-sidecar-port (default: --port + 1)
diff -- python/sglang/srt/entrypoints/openai/protocol.py
@@ -369,20 +369,6 @@ class BatchResponse(BaseModel):
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +4/-4
  - runtime: `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271; `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38; `python/sglang/srt/entrypoints/engine.py` modified +2/-22; `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1; `python/sglang/srt/entrypoints/server_utils.py` modified +1/-1; `python/sglang/srt/entrypoints/EngineBase.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/entrypoints/grpc_server.py`, `python/sglang/srt/entrypoints/openai/protocol.py`, `python/sglang/srt/entrypoints/engine.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52626 - [Doc] cookbook: Update ERNIE 5.5 Flash for the Preview release

- Link: https://github.com/sgl-project/sglang/pull/52626
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`, `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`; associated commits `c7bd81c9a57b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +135/-21, 274 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +88/-0 (88 lines); hunks: -11,6 +11,7 @@ export const config = {; -27,6 +28,9 @@ export const config = {; `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +32/-16 (48 lines); hunks: -42,23 +42,36 @@ For how to launch the image, see [Install → Method 3: Using...; -69,10 +82,12 @@ import { Playground } from "/src/snippets/_playground.jsx";; `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` added +10/-0 (10 lines); hunks: -0,0 +1,10.
- Code diff details:
  - `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +88/-0 (88 lines); hunks: -11,6 +11,7 @@ export const config = {; -27,6 +28,9 @@ export const config = {
  - `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +32/-16 (48 lines); hunks: -42,23 +42,36 @@ For how to launch the image, see [Install → Method 3: Using...; -69,10 +82,12 @@ import { Playground } from "/src/snippets/_playground.jsx";
  - `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` added +10/-0 (10 lines); hunks: -0,0 +1,10
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx
@@ -11,6 +11,7 @@ export const config = {
+      { id: "fp4",  label: "FP4"  },
@@ -27,6 +28,9 @@ export const config = {
+    // FP4 is the Preview chat checkpoint (MXFP4 routed experts, SM100 only);
+    // FP8 / BF16 point at the Base checkpoints served through completions.
+    fp4:  "baidu/ERNIE-5.5-Flash-Preview",
@@ -227,6 +231,90 @@ export const config = {
diff -- docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx
@@ -42,23 +42,36 @@ For how to launch the image, see [Install → Method 3: Using Docker](../../../d
-- **Low-Latency**: ECHO speculative decoding (2 draft steps). Fastest replies for a single user or light load.
+- **Low-Latency**: a speculative draft for the fastest replies under a single user or light load — ECHO (2 draft steps) on FP8 / BF16, the bundled DSpark draft on the FP4 w4a8 rec
-| GPU | FP8 (~280 GB weights) | BF16 (~560 GB weights) |
-| --- | --- | --- |
-| B300 / GB300 (288 GB) | 2 GPUs | 4 GPUs |
-| B200 (192 GB) | 4 GPUs | 8 GPUs |
diff -- python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json
@@ -0,0 +1,10 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +88/-0; `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +32/-16
  - runtime: `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` added +10/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52754 - [Doc] cookbook: Point the ERNIE 5.5 Flash recipes at the Preview ckpt

- Link: https://github.com/sgl-project/sglang/pull/52754
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`, `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`; associated commits `4b40f8cdf159`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +112/-82, 454 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +79/-49 (128 lines); hunks: -1,22 +1,22; -28,11 +28,10 @@ export const config = {; `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` modified +8/-8 (16 lines); hunks: -1,10 +1,10; `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` added +12/-0 (12 lines); hunks: -0,0 +1,12; `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +5/-5 (10 lines); hunks: -1,6 +1,6; -29,7 +29,7 @@ Then run the **Python** output of the command panel below in t....
- Code diff details:
  - `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +79/-49 (128 lines); hunks: -1,22 +1,22; -28,11 +28,10 @@ export const config = {
  - `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` modified +8/-8 (16 lines); hunks: -1,10 +1,10
  - `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` added +12/-0 (12 lines); hunks: -0,0 +1,12
  - `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +5/-5 (10 lines); hunks: -1,6 +1,6; -29,7 +29,7 @@ Then run the **Python** output of the command panel below in t...
  - `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json` added +8/-0 (8 lines); hunks: -0,0 +1,8
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx
@@ -1,22 +1,22 @@
-// FP8 (UE8M0 block scales) and BF16 checkpoints. Each cell uses the fewest GPUs that
-// leave room for the KV cache, with SGLang's defaults otherwise. Every single-node FP8
-// cell is verified; the BF16 cells other than B300 follow from the same memory budget.
+// The ERNIE-5.5-Flash-Preview chat checkpoints: FP4 (MXFP4 routed experts), FP8 (UE8M0
+// block scales) and BF16. Each cell uses the fewest GPUs that leave room for the KV cache,
+// with SGLang's defaults otherwise.
diff -- python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json
@@ -1,10 +1,10 @@
-  {"hw":"b300","mode":"low-latency","verified":"unverified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=b300&quant=fp4&strateg
-  {"hw":"b300","mode":"high-throughput","verified":"unverified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=b300&quant=fp4&str
-  {"hw":"b200","mode":"low-latency","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=b200&quant=fp4&strateg
-  {"hw":"b200","mode":"high-throughput","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=b200&quant=fp4&str
-  {"hw":"gb300","mode":"low-latency","verified":"unverified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=gb300&quant=fp4&strat
-  {"hw":"gb300","mode":"high-throughput","verified":"unverified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=gb300&quant=fp4&s
diff -- python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json
@@ -0,0 +1,12 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +79/-49; `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +5/-5
  - runtime: `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` modified +8/-8; `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` added +12/-0; `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json` added +8/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- Link: https://github.com/sgl-project/sglang/pull/53964
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py`; associated commits `356e47594239`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 982 files, +475/-152267, 165295 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_ernie55_detector.py` modified +0/-64 (64 lines); hunks: -24,49 +24,8; -185,18 +144,6 @@ def test_streaming_matches_non_streaming(self):; symbols: TestErnie5_5ToolCallParser, test_types_come_from_the_tool_schema, test_call_without_block_end_still_parses, test_value_is_parsed_per_schema_type, touching `TestErnie5_5ToolCallParser, test_types_come_from_the_tool_schema, test_call_without_block_end_still_parses`; `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +0/-23 (23 lines); hunks: -23,7 +23,6; -90,16 +89,6 @@ def test_a_pool_with_no_mla_layer_matches_the_base(self):; symbols: test_a_pool_with_no_mla_layer_matches_the_base, TestErnie5_5MlaHostRegions, test_one_region_per_kind_keyed_by_owning_layer, test_a_host_page_is_one_main_page_of_the_device_buffer, touching `test_a_pool_with_no_mla_layer_matches_the_base, TestErnie5_5MlaHostRegions, test_one_region_per_kind_keyed_by_owning_layer`.
- Code diff details:
  - `test/registered/unit/function_call/test_ernie55_detector.py` modified +0/-64 (64 lines); hunks: -24,49 +24,8; -185,18 +144,6 @@ def test_streaming_matches_non_streaming(self):; symbols: TestErnie5_5ToolCallParser, test_types_come_from_the_tool_schema, test_call_without_block_end_still_parses, test_value_is_parsed_per_schema_type
  - `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +0/-23 (23 lines); hunks: -23,7 +23,6; -90,16 +89,6 @@ def test_a_pool_with_no_mla_layer_matches_the_base(self):; symbols: test_a_pool_with_no_mla_layer_matches_the_base, TestErnie5_5MlaHostRegions, test_one_region_per_kind_keyed_by_owning_layer, test_a_host_page_is_one_main_page_of_the_device_buffer
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_ernie55_detector.py
@@ -24,49 +24,8 @@
-_TOOLS = [
-    Tool(
-        type="function",
-        function=Function(
-            name="get_weather",
-            description="weather",
diff -- test/registered/unit/mem_cache/test_ernie55_memory_pool.py
@@ -23,7 +23,6 @@
-from sglang.srt.mem_cache.hicache_storage import PoolName
@@ -90,16 +89,6 @@ def test_a_pool_with_no_mla_layer_matches_the_base(self):
-    def test_one_region_per_kind_keyed_by_owning_layer(self):
-        regions = _pool(num_layers=4, owned=(1, 3)).extra_host_regions()
-        self.assertEqual(
-            [r.pool_name for r in regions],
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_ernie55_detector.py` modified +0/-64; `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +0/-23
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51236 - [Feat] ernie55: Serve the Python chat template, FP4 MegaMoE and DSpark FP8 draft

- Link: https://github.com/sgl-project/sglang/pull/51236
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/ernie55.py`, `python/sglang/srt/configs/ernie55.py`, `python/sglang/srt/entrypoints/openai/serving_ernie55.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`; associated commits `0d4d571d6578`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +622/-49, 1014 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/entrypoints/openai/serving_ernie55.py` added +202/-0 (202 lines); hunks: -0,0 +1,202; symbols: _accepted_render_kwargs, Ernie55ChatEncodingAdapter, __init__, _supported_template_kwargs, touching `_accepted_render_kwargs, Ernie55ChatEncodingAdapter, __init__`; `python/sglang/srt/models/ernie55.py` modified +60/-3 (63 lines); hunks: -40,7 +40,10; -559,6 +562,12 @@ def __init__(; symbols: __init__, _route, mega_moe_buffer, _run_experts, touching `__init__, _route, mega_moe_buffer`; `python/sglang/srt/models/ernie55_dspark.py` modified +31/-14 (45 lines); hunks: -30,7 +30,6; -85,14 +84,8 @@ def __init__(; symbols: __init__, compute_base_logits, _multimax, touching `__init__, compute_base_logits, _multimax`; `python/sglang/srt/configs/ernie55.py` modified +15/-0 (15 lines); hunks: -76,6 +76,21; symbols: check_mega_moe_situ_betas, to_dspark_draft_config, touching `check_mega_moe_situ_betas, to_dspark_draft_config`.
- Code diff details:
  - `python/sglang/srt/entrypoints/openai/serving_ernie55.py` added +202/-0 (202 lines); hunks: -0,0 +1,202; symbols: _accepted_render_kwargs, Ernie55ChatEncodingAdapter, __init__, _supported_template_kwargs
  - `python/sglang/srt/models/ernie55.py` modified +60/-3 (63 lines); hunks: -40,7 +40,10; -559,6 +562,12 @@ def __init__(; symbols: __init__, _route, mega_moe_buffer, _run_experts
  - `python/sglang/srt/models/ernie55_dspark.py` modified +31/-14 (45 lines); hunks: -30,7 +30,6; -85,14 +84,8 @@ def __init__(; symbols: __init__, compute_base_logits, _multimax
  - `python/sglang/srt/configs/ernie55.py` modified +15/-0 (15 lines); hunks: -76,6 +76,21; symbols: check_mega_moe_situ_betas, to_dspark_draft_config
  - `python/sglang/srt/arg_groups/model_overrides/ernie55.py` modified +27/-9 (36 lines); hunks: -19,24 +19,25; -68,15 +69,15 @@ def _validate_features(cfg: Any) -> None:; symbols: _validate_features, _ernie55_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/entrypoints/openai/serving_ernie55.py
@@ -0,0 +1,202 @@
+"""ERNIE 5.5 Flash chat encoding adapter.
+The checkpoint renders its chat template in Python (``ErnieChatTokenizer``),
+not Jinja, so prompts are built by the tokenizer's own
+``apply_chat_template`` rather than the default Jinja path. Reasoning and
+tool-call output use the standard ``ernie55`` text parsers, so this adapter
+owns prompt encoding only (``output`` is ``None``).
diff -- python/sglang/srt/models/ernie55.py
@@ -40,7 +40,10 @@
-from sglang.srt.configs.ernie55 import Ernie5_5_MoeConfig
+from sglang.srt.configs.ernie55 import (
+    Ernie5_5_MoeConfig,
+    check_mega_moe_situ_betas,
+)
@@ -559,6 +562,12 @@ def __init__(
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -30,7 +30,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/entrypoints/openai/serving_ernie55.py` added +202/-0; `python/sglang/srt/models/ernie55.py` modified +60/-3; `python/sglang/srt/models/ernie55_dspark.py` modified +31/-14; `python/sglang/srt/configs/ernie55.py` modified +15/-0; `python/sglang/srt/arg_groups/model_overrides/ernie55.py` modified +27/-9
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/entrypoints/openai/serving_ernie55.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54032 - [Refactor] runtime: Deduplicate tool schema parsing and diffusion weight replies

- Link: https://github.com/sgl-project/sglang/pull/54032
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/ernie55_detector.py`; associated commits `4d1fe240e90e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +94/-244, 509 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/ernie55_detector.py` modified +4/-48 (52 lines); hunks: -36,7 +36,10; -80,53 +83,6 @@ def resolve_local_refs(schema: Any, root: Any, seen: tuple =...; symbols: resolve_local_refs, extract_types_from_schema, convert_param_value_with_types, touching `resolve_local_refs, extract_types_from_schema, convert_param_value_with_types`.
- Code diff details:
  - `python/sglang/srt/function_call/ernie55_detector.py` modified +4/-48 (52 lines); hunks: -36,7 +36,10; -80,53 +83,6 @@ def resolve_local_refs(schema: Any, root: Any, seen: tuple =...; symbols: resolve_local_refs, extract_types_from_schema, convert_param_value_with_types
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/ernie55_detector.py
@@ -36,7 +36,10 @@
-from sglang.srt.function_call.utils import get_schema_properties
+from sglang.srt.function_call.utils import (
+    extract_types_from_schema,
+    get_schema_properties,
+)
@@ -80,53 +83,6 @@ def resolve_local_refs(schema: Any, root: Any, seen: tuple = ()) -> Any:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/ernie55_detector.py` modified +4/-48
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/ernie55_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7.
- Code diff details:
  - `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55054 - [Refactor] moe: Retire the draft MoE swap contexts and read per-model values in a model scope

- Link: https://github.com/sgl-project/sglang/pull/55054
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/ernie55.py`; associated commits `652b1cd65a49`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 84 files, +1286/-622, 4001 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/ernie55.py` modified +7/-6 (13 lines); hunks: -498,6 +498,7 @@ def __init__(; -630,7 +631,7 @@ def _run_experts(self, latent: torch.Tensor, topk_output) ->...; symbols: __init__, _run_experts, forward, touching `__init__, _run_experts, forward`.
- Code diff details:
  - `python/sglang/srt/models/ernie55.py` modified +7/-6 (13 lines); hunks: -498,6 +498,7 @@ def __init__(; -630,7 +631,7 @@ def _run_experts(self, latent: torch.Tensor, topk_output) ->...; symbols: __init__, _run_experts, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -498,6 +498,7 @@ def __init__(
+        self.moe_a2a_backend = get_moe_a2a_backend()
@@ -630,7 +631,7 @@ def _run_experts(self, latent: torch.Tensor, topk_output) -> torch.Tensor:
-            if get_moe_a2a_backend().is_none():
+            if self.moe_a2a_backend.is_none():
@@ -656,7 +657,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-            and get_moe_a2a_backend().is_deepep()
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/ernie55.py` modified +7/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/ernie55.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53957 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/53957
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py`; associated commits `22a8bda2c80b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1259 files, +1284/-1284, 11371 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_ernie55_detector.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7; symbols: TestErnie5_5ToolCallParser, touching `TestErnie5_5ToolCallParser`; `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7.
- Code diff details:
  - `test/registered/unit/function_call/test_ernie55_detector.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7; symbols: TestErnie5_5ToolCallParser
  - `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_ernie55_detector.py
@@ -22,7 +22,7 @@
-register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+register_cpu_ci(est_time=2, suite="base-a-test-cpu")
diff -- test/registered/unit/mem_cache/test_ernie55_memory_pool.py
@@ -27,7 +27,7 @@
-register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+register_cpu_ci(est_time=2, suite="base-a-test-cpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_ernie55_detector.py` modified +1/-1; `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52593 - [Feat] models: Support Ling-3.2 VLM with native MTP and DSpark

- Link: https://github.com/sgl-project/sglang/pull/52593
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/ernie55_dspark.py`; associated commits `3051a62e879b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 70 files, +5174/-276, 7360 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/ernie55_dspark.py` modified +4/-0 (4 lines); hunks: -32,6 +32,7; -177,6 +178,9 @@ def _build_self_attn(config, layer_id, quant_config, prefix,...; symbols: _build_self_attn, Ernie5_5_MoeForCausalLMDSpark, touching `_build_self_attn, Ernie5_5_MoeForCausalLMDSpark`.
- Code diff details:
  - `python/sglang/srt/models/ernie55_dspark.py` modified +4/-0 (4 lines); hunks: -32,6 +32,7; -177,6 +178,9 @@ def _build_self_attn(config, layer_id, quant_config, prefix,...; symbols: _build_self_attn, Ernie5_5_MoeForCausalLMDSpark
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -32,6 +32,7 @@
+from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
@@ -177,6 +178,9 @@ def _build_self_attn(config, layer_id, quant_config, prefix, alt_streams):
+    draft_parallel_spec = DraftParallelSpec(
+        tp_execution=DraftTPExecution.TARGET_LAYOUT, dp_deepep=True
+    )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/ernie55_dspark.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/ernie55_dspark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52590 - [Feat] ernie55: Add FlashIndexer head selection and a HALOps prefill indexer top-k

- Link: https://github.com/sgl-project/sglang/pull/52590
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/ernie55_backend.py`, `python/sglang/srt/models/ernie55.py`, `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py`; associated commits `a67e24ca8ef2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +995/-76, 1481 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: _AttnMetadata, _IndexerMetadata, _dsa_indexer_metadata, TestErnieIndexerKeyRange, touching `_AttnMetadata, _IndexerMetadata, _dsa_indexer_metadata`; `python/sglang/srt/models/ernie55.py` modified +19/-1 (20 lines); hunks: -96,6 +96,7; -112,7 +113,7; symbols: __init__, forward, touching `__init__, forward`; `python/sglang/srt/layers/attention/ernie55_backend.py` modified +5/-0 (5 lines); hunks: -136,6 +136,11 @@ def get_indexer_metadata(self, layer_id: int, forward_batch...; symbols: get_indexer_metadata, touching `get_indexer_metadata`.
- Code diff details:
  - `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: _AttnMetadata, _IndexerMetadata, _dsa_indexer_metadata, TestErnieIndexerKeyRange
  - `python/sglang/srt/models/ernie55.py` modified +19/-1 (20 lines); hunks: -96,6 +96,7; -112,7 +113,7; symbols: __init__, forward
  - `python/sglang/srt/layers/attention/ernie55_backend.py` modified +5/-0 (5 lines); hunks: -136,6 +136,11 @@ def get_indexer_metadata(self, layer_id: int, forward_batch...; symbols: get_indexer_metadata
- Key code excerpts:

```diff
diff -- test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py
@@ -0,0 +1,68 @@
+import dataclasses
+import unittest
+from types import SimpleNamespace
+from typing import Optional, Tuple
+from unittest import mock
+import torch
diff -- python/sglang/srt/models/ernie55.py
@@ -96,6 +96,7 @@
+from sglang.srt.model_loader.loader import DefaultModelLoader
@@ -112,7 +113,7 @@
-from sglang.srt.runtime_context import get_parallel
+from sglang.srt.runtime_context import get_exec, get_model, get_parallel
@@ -929,6 +930,11 @@ def __init__(
+        # FlashIndexer gates only the target's MLA indexers; the MTP draft keeps all heads.
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -136,6 +136,11 @@ def get_indexer_metadata(self, layer_id: int, forward_batch: ForwardBatch):
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py` added +68/-0
  - runtime: `python/sglang/srt/models/ernie55.py` modified +19/-1; `python/sglang/srt/layers/attention/ernie55_backend.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57103 - [Perf] dsa: Build the FlashIndexer gate at construction so HALOps warms up once

- Link: https://github.com/sgl-project/sglang/pull/57103
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`; associated commits `29781401fcfb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +62/-41, 232 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/ernie55.py` modified +27/-9 (36 lines); hunks: -362,6 +362,7 @@ def __init__(; -382,6 +383,7 @@ def __init__(; symbols: __init__, _build_self_attn, touching `__init__, _build_self_attn`; `python/sglang/srt/models/ernie55_dspark.py` modified +4/-1 (5 lines); hunks: -171,7 +171,10 @@ def __init__(; symbols: __init__, _build_self_attn, touching `__init__, _build_self_attn`.
- Code diff details:
  - `python/sglang/srt/models/ernie55.py` modified +27/-9 (36 lines); hunks: -362,6 +362,7 @@ def __init__(; -382,6 +383,7 @@ def __init__(; symbols: __init__, _build_self_attn
  - `python/sglang/srt/models/ernie55_dspark.py` modified +4/-1 (5 lines); hunks: -171,7 +171,10 @@ def __init__(; symbols: __init__, _build_self_attn
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -362,6 +362,7 @@ def __init__(
+        enable_flashindexer: bool = False,
@@ -382,6 +383,7 @@ def __init__(
+            enable_flashindexer=enable_flashindexer,
@@ -704,12 +706,18 @@ def __init__(
+        enable_flashindexer: bool = False,
-            config, layer_id, quant_config, add_prefix("self_attn", prefix), alt_streams
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -171,7 +171,10 @@ def __init__(
-    def _build_self_attn(config, layer_id, quant_config, prefix, alt_streams):
+    def _build_self_attn(
+        config, layer_id, quant_config, prefix, alt_streams, *, enable_flashindexer
+    ):
+        # The draft has no DSA indexer, so there is no FlashIndexer gate to build.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/ernie55.py` modified +27/-9; `python/sglang/srt/models/ernie55_dspark.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56208 - [Feat] ernie55: Add NVIDIA megakernel low-latency decode binding

- Link: https://github.com/sgl-project/sglang/pull/56208
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`, `test/registered/unit/models/test_ernie55_low_latency_binding.py`; associated commits `24102da57920`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +341/-33, 565 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_ernie55_low_latency_binding.py` added +128/-0 (128 lines); hunks: -0,0 +1,128; symbols: TestErnie55LowLatencyBinding, test_disabled_path_needs_no_mega, without_mega, test_attention_conversion_runs_after_quantization, touching `TestErnie55LowLatencyBinding, test_disabled_path_needs_no_mega, without_mega`; `python/sglang/srt/models/ernie55_dspark.py` modified +39/-8 (47 lines); hunks: -36,6 +36,11; -53,6 +58,7; symbols: _compute_q, forward, Ernie5_5DSparkStage, touching `_compute_q, forward, Ernie5_5DSparkStage`; `python/sglang/srt/models/ernie55.py` modified +42/-4 (46 lines); hunks: -46,6 +46,14; -504,6 +512,8 @@ def __init__(; symbols: __init__, _route, forward, touching `__init__, _route, forward`; `python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: register_linear_hooks, has_low_latency_gemm_plan, low_latency_moe_enabled, bind_low_latency_moe, touching `register_linear_hooks, has_low_latency_gemm_plan, low_latency_moe_enabled`.
- Code diff details:
  - `test/registered/unit/models/test_ernie55_low_latency_binding.py` added +128/-0 (128 lines); hunks: -0,0 +1,128; symbols: TestErnie55LowLatencyBinding, test_disabled_path_needs_no_mega, without_mega, test_attention_conversion_runs_after_quantization
  - `python/sglang/srt/models/ernie55_dspark.py` modified +39/-8 (47 lines); hunks: -36,6 +36,11; -53,6 +58,7; symbols: _compute_q, forward, Ernie5_5DSparkStage
  - `python/sglang/srt/models/ernie55.py` modified +42/-4 (46 lines); hunks: -46,6 +46,14; -504,6 +512,8 @@ def __init__(; symbols: __init__, _route, forward
  - `python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: register_linear_hooks, has_low_latency_gemm_plan, low_latency_moe_enabled, bind_low_latency_moe
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_ernie55_low_latency_binding.py
@@ -0,0 +1,128 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
+import builtins
+import unittest
+from types import SimpleNamespace
+from unittest.mock import Mock, patch
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -36,6 +36,11 @@
+from sglang.srt.kernel_plugins.nvidia.binding import megakernel_enabled
+from sglang.srt.kernel_plugins.nvidia.ernie55_low_latency_binding import (
+    bind_low_latency_mhc,
+    has_low_latency_gemm_plan,
+)
@@ -53,6 +58,7 @@
diff -- python/sglang/srt/models/ernie55.py
@@ -46,6 +46,14 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_ernie55_low_latency_binding.py` added +128/-0
  - runtime: `python/sglang/srt/models/ernie55_dspark.py` modified +39/-8; `python/sglang/srt/models/ernie55.py` modified +42/-4; `python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py` added +84/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_ernie55_low_latency_binding.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

- `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: ERNIE-5.5-Flash

```diff
diff -- docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx
@@ -3,8 +3,11 @@ title: ERNIE-5.5-Flash
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
```

### PR #58989 - [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy

- Link: https://github.com/sgl-project/sglang/pull/58989
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`; associated commits `6db9b2958649`
- Generated inventory (not a manual audit): GitHub files API, 268 files, +17824/-17086, 38126 patch lines available.

- `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +0/-0 (0 lines)

### PR #51672 - [Feat] Hy4: Add model and DFly speculative decoding support

- Link: https://github.com/sgl-project/sglang/pull/51672
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/ernie55_backend.py`; associated commits `6328505dbad4`
- Generated inventory (not a manual audit): GitHub files API, 93 files, +8621/-954, 12256 patch lines available.

- `python/sglang/srt/layers/attention/ernie55_backend.py` modified +11/-2 (13 lines); hunks: -26,13 +26,14 @@ class inherits unchanged. The MLA layers run a DSA sub-backe...; -164,23 +165,31 @@ def init_forward_metadata_out_graph(; symbols: inherits, init_forward_metadata_out_graph, _use_triton_sink_decode, _forward_flashmla_sparse

```diff
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -26,13 +26,14 @@ class inherits unchanged. The MLA layers run a DSA sub-backend over
-from typing import TYPE_CHECKING, Optional
+from typing import TYPE_CHECKING, Optional, Tuple
+from sglang.kernels.ops.attention.utils import concat_mla_absorb_q_general
@@ -164,23 +165,31 @@ def init_forward_metadata_out_graph(
+    def _use_triton_sink_decode(self, q_nope, kv_cache, page_table_1, attn_sink):
+        # The indexer excludes the trailing window until _forward_flashmla_sparse.
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- Link: https://github.com/sgl-project/sglang/pull/59086
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/ernie55_detector.py`; associated commits `38aa6c343b0e`
- Generated inventory (not a manual audit): GitHub files API, 331 files, +7634/-15000, 36306 patch lines available.

- `python/sglang/srt/function_call/ernie55_detector.py` modified +2/-33 (35 lines); hunks: -30,7 +30,7; -165,7 +165,7 @@ def _json_string_body(text: str) -> str:; symbols: _json_string_body, Ernie5_5Detector, __init__, _extract

```diff
diff -- python/sglang/srt/function_call/ernie55_detector.py
@@ -30,7 +30,7 @@
-from sglang.srt.function_call.base_format_detector import BaseFormatDetector
+from sglang.srt.function_call.base_format_detector import InvokeFormatDetector
@@ -165,7 +165,7 @@ def _json_string_body(text: str) -> str:
-class Ernie5_5Detector(BaseFormatDetector):
+class Ernie5_5Detector(InvokeFormatDetector):
@@ -180,12 +180,6 @@ def __init__(self):
```

### PR #61405 - [Fix] attention: Accept layer_id in Ernie5_5MlaAttnBackend._forward_flashmla_sparse

- Link: https://github.com/sgl-project/sglang/pull/61405
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/ernie55_backend.py`; associated commits `819d13934944`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +2/-0, 16 patch lines available.

- `python/sglang/srt/layers/attention/ernie55_backend.py` modified +2/-0 (2 lines); hunks: -180,13 +180,15 @@ def _forward_flashmla_sparse(; symbols: _forward_flashmla_sparse

```diff
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -180,13 +180,15 @@ def _forward_flashmla_sparse(
+        layer_id: Optional[int] = None,
+        self._fused_mla_q_stash = None
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
