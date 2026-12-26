# TokenSpeed Qwen4-Exp (Qwen3.8-Flash-Next) Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `python/tokenspeed/runtime/configs/qwen4_exp_config.py` | [#1257](https://github.com/lightseekorg/tokenspeed/pull/1257), [#1362](https://github.com/lightseekorg/tokenspeed/pull/1362), [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3176](https://github.com/lightseekorg/tokenspeed/pull/3176), [#3656](https://github.com/lightseekorg/tokenspeed/pull/3656), [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) |
| `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` | [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416), [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#2926](https://github.com/lightseekorg/tokenspeed/pull/2926) |
| `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` | [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416), [#1783](https://github.com/lightseekorg/tokenspeed/pull/1783), [#1797](https://github.com/lightseekorg/tokenspeed/pull/1797), [#2726](https://github.com/lightseekorg/tokenspeed/pull/2726) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/qwen4_exp.py` | [#1257](https://github.com/lightseekorg/tokenspeed/pull/1257), [#1278](https://github.com/lightseekorg/tokenspeed/pull/1278) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` | [#1257](https://github.com/lightseekorg/tokenspeed/pull/1257), [#1278](https://github.com/lightseekorg/tokenspeed/pull/1278), [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416), [#1797](https://github.com/lightseekorg/tokenspeed/pull/1797), [#2726](https://github.com/lightseekorg/tokenspeed/pull/2726), [#3389](https://github.com/lightseekorg/tokenspeed/pull/3389), [#3564](https://github.com/lightseekorg/tokenspeed/pull/3564), [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) |
| `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` | [#1361](https://github.com/lightseekorg/tokenspeed/pull/1361), [#1362](https://github.com/lightseekorg/tokenspeed/pull/1362), [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416), [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3176](https://github.com/lightseekorg/tokenspeed/pull/3176), [#3575](https://github.com/lightseekorg/tokenspeed/pull/3575), [#3656](https://github.com/lightseekorg/tokenspeed/pull/3656) |
| `python/tokenspeed/runtime/models/qwen4_exp.py` | [#1257](https://github.com/lightseekorg/tokenspeed/pull/1257), [#1361](https://github.com/lightseekorg/tokenspeed/pull/1361), [#1362](https://github.com/lightseekorg/tokenspeed/pull/1362), [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416), [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3004](https://github.com/lightseekorg/tokenspeed/pull/3004), [#3208](https://github.com/lightseekorg/tokenspeed/pull/3208), [#3575](https://github.com/lightseekorg/tokenspeed/pull/3575), [#3656](https://github.com/lightseekorg/tokenspeed/pull/3656), [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147), [#4244](https://github.com/lightseekorg/tokenspeed/pull/4244), [#4315](https://github.com/lightseekorg/tokenspeed/pull/4315) |
| `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221), [#4315](https://github.com/lightseekorg/tokenspeed/pull/4315) |
| `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` | [#1257](https://github.com/lightseekorg/tokenspeed/pull/1257), [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416), [#2223](https://github.com/lightseekorg/tokenspeed/pull/2223), [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3001](https://github.com/lightseekorg/tokenspeed/pull/3001), [#3009](https://github.com/lightseekorg/tokenspeed/pull/3009), [#3208](https://github.com/lightseekorg/tokenspeed/pull/3208), [#3437](https://github.com/lightseekorg/tokenspeed/pull/3437), [#3575](https://github.com/lightseekorg/tokenspeed/pull/3575) |
| `test/runtime/execution/test_qwen4_exp_prefill_graph.py` | [#1783](https://github.com/lightseekorg/tokenspeed/pull/1783), [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662) |
| `test/runtime/models/test_qwen4_exp_draft_quantization.py` | [#4193](https://github.com/lightseekorg/tokenspeed/pull/4193) |
| `test/runtime/test_qwen4_exp.py` | [#1257](https://github.com/lightseekorg/tokenspeed/pull/1257), [#1278](https://github.com/lightseekorg/tokenspeed/pull/1278), [#1323](https://github.com/lightseekorg/tokenspeed/pull/1323), [#1361](https://github.com/lightseekorg/tokenspeed/pull/1361), [#1362](https://github.com/lightseekorg/tokenspeed/pull/1362), [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416), [#1783](https://github.com/lightseekorg/tokenspeed/pull/1783), [#2223](https://github.com/lightseekorg/tokenspeed/pull/2223), [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#2726](https://github.com/lightseekorg/tokenspeed/pull/2726), [#3001](https://github.com/lightseekorg/tokenspeed/pull/3001), [#3004](https://github.com/lightseekorg/tokenspeed/pull/3004), ... (19 total) |
| `test/runtime/test_qwen4_exp_aux_capture.py` | [#4315](https://github.com/lightseekorg/tokenspeed/pull/4315) |
| `test/runtime/test_qwen4_exp_cache_without_gdn.py` | [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416), [#3389](https://github.com/lightseekorg/tokenspeed/pull/3389), [#3564](https://github.com/lightseekorg/tokenspeed/pull/3564) |
| `test/runtime/test_qwen4_exp_fp4_kv.py` | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) |
| `test/runtime/test_qwen4_exp_monokernel_prepare.py` | [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `test/runtime/test_qwen4_exp_monokernel_seam.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4315](https://github.com/lightseekorg/tokenspeed/pull/4315) |
| `test/runtime/test_qwen4_exp_ple_backend.py` | [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416), [#1797](https://github.com/lightseekorg/tokenspeed/pull/1797) |
| `test/runtime/test_qwen4_exp_ple_prefetch_timing.py` | [#1362](https://github.com/lightseekorg/tokenspeed/pull/1362), [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/README.md` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/__init__.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/dims.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/gdn.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/hc.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/moe.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/moe_bf16.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/out_proj.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/ple.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/qsa.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/weights.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/qwen4_exp/monokernel/layer_bench.py` | [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/qwen4_exp/__init__.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/qwen4_exp/monokernel/README.md` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/qwen4_exp/monokernel/__init__.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/qwen4_exp/monokernel/gluon.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/qwen4_exp/monokernel/triton.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/qwen4_exp_reference.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_gdn_gfx950.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_hc_gfx950.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3144](https://github.com/lightseekorg/tokenspeed/pull/3144), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_moe_bf16_gfx950.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_moe_gfx950.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_qsa_gfx950.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957), [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) |
| `tokenspeed-kernel/test/ops/model/qwen4_exp/monokernel/test_qwen4_exp_mtp_fuse_inputs.py` | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662), [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904) |
| `tokenspeed-kernel/test/ops/test_qwen4_exp_qsa.py` | [#1257](https://github.com/lightseekorg/tokenspeed/pull/1257), [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416) |

## PR Coverage Summary

- Git timeline checked through [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc) on 2026-12-26
- Git-traced PRs: 30
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 30
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-08-27 | [#1257](https://github.com/lightseekorg/tokenspeed/pull/1257) | merged | feat: add Qwen3.8-flash-next support | `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` |
| 2026-08-28 | [#1278](https://github.com/lightseekorg/tokenspeed/pull/1278) | merged | fix(L2): support L2 cache for qwen3.8-flash-next | `python/tokenspeed/runtime/layers/attention/kv_cache/qwen4_exp.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` |
| 2026-09-01 | [#1323](https://github.com/lightseekorg/tokenspeed/pull/1323) | merged | perf(qwen4): optimize gated residual kernels and PDL | `test/runtime/test_qwen4_exp.py`, `python/tokenspeed/runtime/layers/hyperconnection.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/triton.py` |
| 2026-09-03 | [#1361](https://github.com/lightseekorg/tokenspeed/pull/1361) | merged | refactor(ple): reorganize kernels and optimize qwen4-exp execution | `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` |
| 2026-09-13 | [#1416](https://github.com/lightseekorg/tokenspeed/pull/1416) | merged | refactor(attention): compose Qwen4-Exp QSA and PLE backends | `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py`, `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` |
| 2026-09-24 | [#1362](https://github.com/lightseekorg/tokenspeed/pull/1362) | merged | feat(ple): support qwen3.8-flash-next PLE offloading | `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/configs/qwen4_exp_config.py` |
| 2026-09-26 | [#1797](https://github.com/lightseekorg/tokenspeed/pull/1797) | merged | feat(attention): let Qwen4-Exp's PLE and QSA indexer take a replacement pool | `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `test/runtime/test_qwen4_exp_ple_backend.py` |
| 2026-10-10 | [#1783](https://github.com/lightseekorg/tokenspeed/pull/1783) | merged | feat(qwen4-exp): enable breakable prefill graphs for variable lengths | `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py`, `test/runtime/execution/test_qwen4_exp_prefill_graph.py`, `test/runtime/test_qwen4_exp.py` |
| 2026-10-12 | [#2223](https://github.com/lightseekorg/tokenspeed/pull/2223) | merged | feat(amd): enable Qwen3.8-Flash-Next MXFP4 TP2 on gfx950 | `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `test/runtime/test_qwen4_exp.py` |
| 2026-11-03 | [#2726](https://github.com/lightseekorg/tokenspeed/pull/2726) | merged | fix(cache): share Qwen4-Exp PLE state planes under FP8 KV | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py`, `test/runtime/test_qwen4_exp.py` |
| 2026-11-04 | [#3001](https://github.com/lightseekorg/tokenspeed/pull/3001) | merged | fix(qwen4): align MTP with the target LM-head layout | `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `test/runtime/test_qwen4_exp.py` |
| 2026-11-05 | [#3004](https://github.com/lightseekorg/tokenspeed/pull/3004) | merged | fix(qwen4): align hyper-connection residual rows with attention TP | `python/tokenspeed/runtime/models/qwen4_exp.py`, `test/runtime/test_qwen4_exp.py` |
| 2026-11-05 | [#3009](https://github.com/lightseekorg/tokenspeed/pull/3009) | merged | fix(qwen4): share the complete target LM head with the draft | `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `test/runtime/test_qwen4_exp.py` |
| 2026-11-06 | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662) | merged | feat(monokernel): opt-in decode monokernels on gfx950 for Qwen3.8-Flash-Next-Quark-MXFP4 | `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` |
| 2026-11-07 | [#2926](https://github.com/lightseekorg/tokenspeed/pull/2926) | merged | perf(gdn): capture Qwen4-Exp GDN layers inside prefill graphs | `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` |
| 2026-11-07 | [#3144](https://github.com/lightseekorg/tokenspeed/pull/3144) | merged | fix(test): pass rows_aligned in the Qwen4 exp delta-layer replay test | `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` |
| 2026-11-08 | [#3176](https://github.com/lightseekorg/tokenspeed/pull/3176) | merged | fix(qwen4-exp): keep an FP8 checkpoint's PLE table in FP8 by default | `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `test/runtime/test_qwen4_exp.py` |
| 2026-11-10 | [#3208](https://github.com/lightseekorg/tokenspeed/pull/3208) | merged | feat(moe): support Qwen4 MXFP4 MegaMoE with DeepGEMM | `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `test/runtime/test_qwen4_exp.py` |
| 2026-11-15 | [#3437](https://github.com/lightseekorg/tokenspeed/pull/3437) | merged | perf(spec): split Qwen4-Exp MTP extend rounds and drop the step-0 graphs | `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` |
| 2026-11-18 | [#3389](https://github.com/lightseekorg/tokenspeed/pull/3389) | merged | feat(cache): enable FlatKV by default for Qwen4-Exp | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `test/runtime/test_qwen4_exp_cache_without_gdn.py`, `test/runtime/test_qwen4_exp.py` |
| 2026-11-19 | [#3575](https://github.com/lightseekorg/tokenspeed/pull/3575) | merged | feat(qwen4-exp): use per-tensor FP8 for online PLE quantization | `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` |
| 2026-11-19 | [#3564](https://github.com/lightseekorg/tokenspeed/pull/3564) | merged | feat(cache): pack FlatKV per Qwen4-Exp pipeline stage | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `test/runtime/test_qwen4_exp_cache_without_gdn.py` |
| 2026-11-26 | [#3656](https://github.com/lightseekorg/tokenspeed/pull/3656) | merged | feat(qwen4-exp): support configurable PLE table layouts and NUMA-aware host allocation | `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` |
| 2026-11-28 | [#3904](https://github.com/lightseekorg/tokenspeed/pull/3904) | merged | perf(qwen4_exp): monokernel for 8 rows and an FP8 PLE table | `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/moe.py` |
| 2026-11-29 | [#3957](https://github.com/lightseekorg/tokenspeed/pull/3957) | merged | monokernel(qwen4_exp): FP8 KV and weights, faster QSA verify stages | `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `tokenspeed-kernel/benchmarks/amd/gfx950/qwen4_exp/monokernel/layer_bench.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/qsa.py` |
| 2026-12-04 | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) | merged | feat(qwen4): support NVFP4 QSA KV cache and MoE checkpoints | `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp.py` |
| 2026-12-04 | [#4193](https://github.com/lightseekorg/tokenspeed/pull/4193) | merged | perf(qwen4): serve Qwen4-35B-A3B on gfx950 with existing kernels | `test/runtime/models/test_qwen4_exp_draft_quantization.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md`, `python/tokenspeed/runtime/utils/server_args.py` |
| 2026-12-06 | [#4244](https://github.com/lightseekorg/tokenspeed/pull/4244) | merged | perf(kernel): fuse Qwen4-Exp gated residual mixing in prefill | `python/tokenspeed/runtime/models/qwen4_exp.py` |
| 2026-12-10 | [#4315](https://github.com/lightseekorg/tokenspeed/pull/4315) | merged | feat(spec): support DFlash2 drafts for Qwen4-35B-A3B | `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `test/runtime/test_qwen4_exp_aux_capture.py` |
| 2026-12-14 | [#4221](https://github.com/lightseekorg/tokenspeed/pull/4221) | merged | feat(kernel): serve Qwen4-35B-A3B in the gfx950 Qwen4-Exp decode monokernels | `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/qsa.py` |

## Per-PR Diff Audit Cards

### PR #1257 - feat: add Qwen3.8-flash-next support

- Link: https://github.com/lightseekorg/tokenspeed/pull/1257
- Status/date: merged / 2026-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/qwen4_exp.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` and 7 files; associated commits `ce67c25fe344`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +12462/-84, 13245 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp.py` added +905/-0 (905 lines); hunks: -0,0 +1,905; symbols: _qwen4_exp_uses_sigmoid_output_gate, _qwen4_exp_uses_sparse_moe, _build_qwen4_exp_mlp, _Qwen4ExpRMSNormGated, touching `_qwen4_exp_uses_sigmoid_output_gate, _qwen4_exp_uses_sparse_moe, _build_qwen4_exp_mlp`; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` added +351/-0 (351 lines); hunks: -0,0 +1,351; symbols: _resolve_mtp_quant_config, _mtp_index_sharing_enabled, _build_mtp_lm_head, Qwen4ExpDraftAttentionDecoderLayer, touching `_resolve_mtp_quant_config, _mtp_index_sharing_enabled, _build_mtp_lm_head`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: Qwen4ExpRecipe, prefix_granularity, max_padding_fraction, _ple_fields, touching `Qwen4ExpRecipe, prefix_granularity, max_padding_fraction`; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` added +192/-0 (192 lines); hunks: -0,0 +1,192; symbols: Qwen4ExpVisionConfig, Qwen4ExpTextConfig, __init__, layers_block_type, touching `Qwen4ExpVisionConfig, Qwen4ExpTextConfig, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp.py` added +905/-0 (905 lines); hunks: -0,0 +1,905; symbols: _qwen4_exp_uses_sigmoid_output_gate, _qwen4_exp_uses_sparse_moe, _build_qwen4_exp_mlp, _Qwen4ExpRMSNormGated
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` added +351/-0 (351 lines); hunks: -0,0 +1,351; symbols: _resolve_mtp_quant_config, _mtp_index_sharing_enabled, _build_mtp_lm_head, Qwen4ExpDraftAttentionDecoderLayer
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: Qwen4ExpRecipe, prefix_granularity, max_padding_fraction, _ple_fields
  - `python/tokenspeed/runtime/configs/qwen4_exp_config.py` added +192/-0 (192 lines); hunks: -0,0 +1,192; symbols: Qwen4ExpVisionConfig, Qwen4ExpTextConfig, __init__, layers_block_type
  - `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: qwen4_exp_linear_backend, Qwen4ExpMambaAttnBackend, __init__, _preallocate_aux_verify_workspace
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -0,0 +1,905 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/qwen4_exp_nextn.py
@@ -0,0 +1,351 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py
@@ -0,0 +1,255 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp.py` added +905/-0; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` added +351/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` added +255/-0; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` added +192/-0; `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` added +154/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/qwen4_exp.py` added +72/-0
  - tests: `test/runtime/test_qwen4_exp.py` added +2424/-0; `tokenspeed-kernel/test/ops/test_qwen4_exp_qsa.py` added +1360/-0
- Risk and verification: The diff ships test coverage in `test/runtime/execution/test_breakable_cuda_graph.py`, `test/runtime/layers/test_vocab_parallel_embedding.py`, `test/runtime/test_drafter_accept_indexing.py`, `test/runtime/test_fp8_linear_online_block_quant.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1278 - fix(L2): support L2 cache for qwen3.8-flash-next

- Link: https://github.com/lightseekorg/tokenspeed/pull/1278
- Status/date: merged / 2026-08-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/qwen4_exp.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `test/runtime/test_qwen4_exp.py`; associated commits `6bfbd61f5870`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +221/-55, 749 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/qwen4_exp.py` modified +8/-3 (11 lines); hunks: -26,18 +26,23; -60,13 +65,13 @@ def qsa_rope_position_field(layer_id: int) -> str:; symbols: qwen4_exp_ple_context_field, qwen4_exp_ple_conv_field, qsa_raw_key_field, qsa_rope_position_field, touching `qwen4_exp_ple_context_field, qwen4_exp_ple_conv_field, qsa_raw_key_field`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +6/-4 (10 lines); hunks: -30,14 +30,14; -83,10 +83,12 @@ def max_padding_fraction(self) -> float:; symbols: max_padding_fraction, _ple_fields, touching `max_padding_fraction, _ple_fields`; `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` modified +2/-3 (5 lines); hunks: -33,7 +33,6; -96,10 +95,10 @@ def _ensure_ple_verify_scratch(self, max_bs: int, draft_toke...; symbols: _ensure_ple_verify_scratch, ple_verify_scratch, touching `_ensure_ple_verify_scratch, ple_verify_scratch`; `test/runtime/test_qwen4_exp.py` modified +49/-13 (62 lines); hunks: -25,6 +25,7; -69,11 +70,11; symbols: test_qwen4_exp_qsa_publishes_and_reuses_context_topk, fields, touching `test_qwen4_exp_qsa_publishes_and_reuses_context_topk, fields`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/qwen4_exp.py` modified +8/-3 (11 lines); hunks: -26,18 +26,23; -60,13 +65,13 @@ def qsa_rope_position_field(layer_id: int) -> str:; symbols: qwen4_exp_ple_context_field, qwen4_exp_ple_conv_field, qsa_raw_key_field, qsa_rope_position_field
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +6/-4 (10 lines); hunks: -30,14 +30,14; -83,10 +83,12 @@ def max_padding_fraction(self) -> float:; symbols: max_padding_fraction, _ple_fields
  - `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` modified +2/-3 (5 lines); hunks: -33,7 +33,6; -96,10 +95,10 @@ def _ensure_ple_verify_scratch(self, max_bs: int, draft_toke...; symbols: _ensure_ple_verify_scratch, ple_verify_scratch
  - `test/runtime/test_qwen4_exp.py` modified +49/-13 (62 lines); hunks: -25,6 +25,7; -69,11 +70,11; symbols: test_qwen4_exp_qsa_publishes_and_reuses_context_topk, fields
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/qwen4_exp.py
@@ -26,18 +26,23 @@
-QWEN4_EXP_PLE_CONTEXT_FIELD = "qwen4_exp.ple.context"
+def qwen4_exp_ple_context_field(layer_id: int) -> str:
+    """Return the shared PLE context field owned by its first consumer."""
+    return f"layer.{layer_id}.qwen4_exp.ple.context"
-    return f"qwen4_exp.ple.layer.{layer_id}.conv"
+    return f"layer.{layer_id}.qwen4_exp.ple.conv"
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py
@@ -30,14 +30,14 @@
-    QWEN4_EXP_PLE_CONTEXT_FIELD,
+    qwen4_exp_ple_context_field,
@@ -83,10 +83,12 @@ def max_padding_fraction(self) -> float:
+        ple_layer_ids = tuple(self._text_config.short_conv_layer_ids)
+        context_field = qwen4_exp_ple_context_field(min(ple_layer_ids))
-                QWEN4_EXP_PLE_CONTEXT_FIELD,
diff -- python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py
@@ -33,7 +33,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/qwen4_exp.py` modified +8/-3; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +6/-4; `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` modified +2/-3
  - tests: `test/runtime/test_qwen4_exp.py` modified +49/-13
- Risk and verification: The diff ships test coverage in `test/ci/README.md`, `test/ci/eval/qwen3.8-flash-next-fp8-evalscope-gsm8k.yaml`, `test/ci_system/test_eval_configs.py`, `test/runtime/test_cache_setup.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1323 - perf(qwen4): optimize gated residual kernels and PDL

- Link: https://github.com/lightseekorg/tokenspeed/pull/1323
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_qwen4_exp.py`; associated commits `a89524374466`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +2232/-337, 2870 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_qwen4_exp.py` modified +24/-83 (107 lines); hunks: -79,7 +79,7; -226,6 +226,7 @@ def test_qwen4_exp_flat_config_preserves_text_rope_parameter...; symbols: test_qwen4_exp_flat_config_preserves_text_rope_parameters, test_hyperconnection_mix_and_combine_shapes, test_hyperconnection_norm_for_reuses_the_mix_time_norm, touching `test_qwen4_exp_flat_config_preserves_text_rope_parameters, test_hyperconnection_mix_and_combine_shapes, test_hyperconnection_norm_for_reuses_the_mix_time_norm`; `python/tokenspeed/runtime/layers/hyperconnection.py` modified +63/-240 (303 lines); hunks: -26,9 +26,12; -43,6 +46,12 @@ class HyperConnectionConfig:; symbols: HyperConnectionConfig, __post_init__, _matching_rows, GroupedGemmaRMSNorm, touching `HyperConnectionConfig, __post_init__, _matching_rows`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/triton.py` added +610/-0 (610 lines); hunks: -0,0 +1,610; symbols: _projection_epilogue_kernel, _mix_epilogue_kernel, _combine_kernel, _grid_barrier, touching `_projection_epilogue_kernel, _mix_epilogue_kernel, _combine_kernel`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/__init__.py` added +297/-0 (297 lines); hunks: -0,0 +1,297; symbols: _flatten_rows, _same_tensor_contract, prepare_gated_residual_weight_cache, gated_residual_mix, touching `_flatten_rows, _same_tensor_contract, prepare_gated_residual_weight_cache`.
- Code diff details:
  - `test/runtime/test_qwen4_exp.py` modified +24/-83 (107 lines); hunks: -79,7 +79,7; -226,6 +226,7 @@ def test_qwen4_exp_flat_config_preserves_text_rope_parameter...; symbols: test_qwen4_exp_flat_config_preserves_text_rope_parameters, test_hyperconnection_mix_and_combine_shapes, test_hyperconnection_norm_for_reuses_the_mix_time_norm
  - `python/tokenspeed/runtime/layers/hyperconnection.py` modified +63/-240 (303 lines); hunks: -26,9 +26,12; -43,6 +46,12 @@ class HyperConnectionConfig:; symbols: HyperConnectionConfig, __post_init__, _matching_rows, GroupedGemmaRMSNorm
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/triton.py` added +610/-0 (610 lines); hunks: -0,0 +1,610; symbols: _projection_epilogue_kernel, _mix_epilogue_kernel, _combine_kernel, _grid_barrier
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/__init__.py` added +297/-0 (297 lines); hunks: -0,0 +1,297; symbols: _flatten_rows, _same_tensor_contract, prepare_gated_residual_weight_cache, gated_residual_mix
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/cute_dsl.py` added +226/-0 (226 lines); hunks: -0,0 +1,226; symbols: _round_up, _CachedPaddedWeight, _copy_padded_up_weight, _prepare_padded_up_weight
- Key code excerpts:

```diff
diff -- test/runtime/test_qwen4_exp.py
@@ -79,7 +79,7 @@
-    not torch.cuda.is_available(), reason="QSA indexer kernels require CUDA"
+    not torch.cuda.is_available(), reason="requires a CUDA device"
@@ -226,6 +226,7 @@ def test_qwen4_exp_flat_config_preserves_text_rope_parameters() -> None:
+@_requires_cuda
@@ -234,17 +235,18 @@ def test_hyperconnection_mix_and_combine_shapes() -> None:
-    )
diff -- python/tokenspeed/runtime/layers/hyperconnection.py
@@ -26,9 +26,12 @@
-import triton
-import triton.language as tl
-from tokenspeed_kernel.platform import pdl_enabled
+from tokenspeed_kernel import (
+    gated_residual_combine,
+    gated_residual_mix,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/triton.py
@@ -0,0 +1,610 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_qwen4_exp.py` modified +24/-83
  - runtime: `python/tokenspeed/runtime/layers/hyperconnection.py` modified +63/-240; `tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/triton.py` added +610/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/__init__.py` added +297/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/hyperconnection/cute_dsl.py` added +226/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/triton.py` modified +103/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/ll_bf16/__init__.py` modified +57/-12
- Risk and verification: The diff ships test coverage in `test/runtime/test_hyperconnection_kernel_boundary.py`, `test/runtime/test_qwen4_exp.py`, `tokenspeed-kernel/test/ops/bench_hyperconnection.py`, `tokenspeed-kernel/test/ops/gemm/test_ll_bf16_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1361 - refactor(ple): reorganize kernels and optimize qwen4-exp execution

- Link: https://github.com/lightseekorg/tokenspeed/pull/1361
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `python/tokenspeed/runtime/models/qwen4_exp.py`, `test/runtime/test_qwen4_exp.py`; associated commits `88d2e7a5b841`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +1446/-664, 2399 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` renamed +124/-587 (711 lines); hunks: -26,9 +26,13; -56,6 +60,15; symbols: _is_prime, quantize_ple_embedding_rows, _ngram_ids_kernel, _ple_page_gather_kernel, touching `_is_prime, quantize_ple_embedding_rows, _ngram_ids_kernel`; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +5/-5 (10 lines); hunks: -55,6 +55,11; -73,11 +78,6; `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` modified +1/-1 (2 lines); hunks: -43,7 +43,7; symbols: qwen4_exp_linear_backend, touching `qwen4_exp_linear_backend`; `test/runtime/test_qwen4_exp.py` modified +42/-14 (56 lines); hunks: -59,6 +59,15; -68,15 +77,6; symbols: test_ngram_ids_anchor_rewrite_matches_legacy, test_ngram_ids_flat_kernel_matches_legacy, test_ple_final_context_matches_token_contexts, matches, touching `test_ngram_ids_anchor_rewrite_matches_legacy, test_ngram_ids_flat_kernel_matches_legacy, test_ple_final_context_matches_token_contexts`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` renamed +124/-587 (711 lines); hunks: -26,9 +26,13; -56,6 +60,15; symbols: _is_prime, quantize_ple_embedding_rows, _ngram_ids_kernel, _ple_page_gather_kernel
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +5/-5 (10 lines); hunks: -55,6 +55,11; -73,11 +78,6
  - `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` modified +1/-1 (2 lines); hunks: -43,7 +43,7; symbols: qwen4_exp_linear_backend
  - `test/runtime/test_qwen4_exp.py` modified +42/-14 (56 lines); hunks: -59,6 +59,15; -68,15 +77,6; symbols: test_ngram_ids_anchor_rewrite_matches_legacy, test_ngram_ids_flat_kernel_matches_legacy, test_ple_final_context_matches_token_contexts, matches
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/qwen4_exp_ple.py
@@ -26,9 +26,13 @@
-import triton
-import triton.language as tl
-from tokenspeed_kernel.platform import pdl_enabled
+from tokenspeed_kernel.ops.ple import (
+    ple_conv_sequences,
+    ple_gate_norm,
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -55,6 +55,11 @@
+from tokenspeed.runtime.layers.qwen4_exp_ple import (
+    Qwen4ExpNGramEmbedding,
+    Qwen4ExpPLELayer,
+    quantize_ple_embedding_rows,
+)
@@ -73,11 +78,6 @@
diff -- python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py
@@ -43,7 +43,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` renamed +124/-587; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +5/-5; `python/tokenspeed/runtime/layers/attention/backends/qwen4_exp.py` modified +1/-1
  - tests: `test/runtime/test_qwen4_exp.py` modified +42/-14
- Risk and verification: The diff ships test coverage in `test/gemm_tuning/tune_route.py`, `test/runtime/test_qwen4_exp.py`, `tokenspeed-kernel/test/ops/gemm/test_routed_gemv.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1416 - refactor(attention): compose Qwen4-Exp QSA and PLE backends

- Link: https://github.com/lightseekorg/tokenspeed/pull/1416
- Status/date: merged / 2026-09-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `python/tokenspeed/runtime/models/qwen4_exp.py` and 10 files; associated commits `d3b2998c79e1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 55 files, +5564/-2131, 9777 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` added +473/-0 (473 lines); hunks: -0,0 +1,473; symbols: PLEForwardMetadata, Qwen4ExpPLEBackend, __init__, _cache_fields, touching `PLEForwardMetadata, Qwen4ExpPLEBackend, __init__`; `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` modified +172/-138 (310 lines); hunks: -18,155 +18,189; symbols: qwen4_exp_linear_backend, Qwen4ExpMambaAttnBackend, __init__, _preallocate_aux_verify_workspace, touching `qwen4_exp_linear_backend, Qwen4ExpMambaAttnBackend, __init__`; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +25/-104 (129 lines); hunks: -23,7 +23,6; -45,7 +44,11; symbols: __init__, _load_kv_proj_shard, _linear_backend, _ple_backend, touching `__init__, _load_kv_proj_shard, _linear_backend`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +70/-24 (94 lines); hunks: -136,18 +136,23 @@ def _qsa_compress_ratio(self) -> int:; -167,10 +172,7 @@ def _qsa_fields(; symbols: _qsa_compress_ratio, _qsa_target_layers, _qsa_layers, _qsa_fields, touching `_qsa_compress_ratio, _qsa_target_layers, _qsa_layers`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` added +473/-0 (473 lines); hunks: -0,0 +1,473; symbols: PLEForwardMetadata, Qwen4ExpPLEBackend, __init__, _cache_fields
  - `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` modified +172/-138 (310 lines); hunks: -18,155 +18,189; symbols: qwen4_exp_linear_backend, Qwen4ExpMambaAttnBackend, __init__, _preallocate_aux_verify_workspace
  - `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +25/-104 (129 lines); hunks: -23,7 +23,6; -45,7 +44,11; symbols: __init__, _load_kv_proj_shard, _linear_backend, _ple_backend
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +70/-24 (94 lines); hunks: -136,18 +136,23 @@ def _qsa_compress_ratio(self) -> int:; -167,10 +172,7 @@ def _qsa_fields(; symbols: _qsa_compress_ratio, _qsa_target_layers, _qsa_layers, _qsa_fields
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +28/-23 (51 lines); hunks: -95,42 +95,47 @@ def _attn(; symbols: _attn, _qsa_attention, forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py
@@ -0,0 +1,473 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py
@@ -18,155 +18,189 @@
-"""Qwen4-Exp extensions for the hybrid GDN attention backend."""
+"""Qwen4-Exp composition of attention, PLE and QSA cache consumers."""
-from collections.abc import Iterable
-from typing_extensions import override
-from tokenspeed.runtime.layers.attention.backends.base import CudaGraphSupport
-from tokenspeed.runtime.layers.attention.backends.state.mamba import (
diff -- python/tokenspeed/runtime/layers/qwen4_exp_ple.py
@@ -23,7 +23,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` added +473/-0; `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` modified +172/-138; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +25/-104; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +70/-24; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +28/-23; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +6/-35
  - tests: `test/runtime/test_qwen4_exp.py` modified +495/-500; `test/runtime/test_qwen4_exp_ple_backend.py` added +343/-0
- Risk and verification: The diff ships test coverage in `test/runtime/distributed/test_draft_moe_capture_global_bs.py`, `test/runtime/models/test_qwen3_moe_models.py`, `test/runtime/test_cache_group_router.py`, `test/runtime/test_cache_setup.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1362 - feat(ple): support qwen3.8-flash-next PLE offloading

- Link: https://github.com/lightseekorg/tokenspeed/pull/1362
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `python/tokenspeed/runtime/models/qwen4_exp.py`, `test/runtime/test_qwen4_exp.py`, `test/runtime/test_qwen4_exp_ple_prefetch_timing.py`; associated commits `b19403208c0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +2818/-327, 3949 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +251/-179 (430 lines); hunks: -23,6 +23,7; -31,12 +32,13; symbols: _nth_prime_after, quantize_ple_embedding_rows, Qwen4ExpNGramEmbedding, __init__, touching `_nth_prime_after, quantize_ple_embedding_rows, Qwen4ExpNGramEmbedding`; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +34/-63 (97 lines); hunks: -23,7 +23,6; -37,6 +36,10; symbols: load_kv_cache_scales, _start_ple_prefetch, forward, _copy_ple_shard, touching `load_kv_cache_scales, _start_ple_prefetch, forward`; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +12/-0 (12 lines); hunks: -22,6 +22,8; -55,6 +57,7 @@ def __init__(; symbols: __init__, touching `__init__`; `test/runtime/test_qwen4_exp.py` modified +588/-20 (608 lines); hunks: -20,10 +20,16; -34,6 +40,7; symbols: test_qwen4_exp_config_normalizes_layer_and_ple_geometry, test_qwen4_exp_ple_offload_default, test_qwen4_exp_flat_config_preserves_text_rope_parameters, _ple_layer_stub, touching `test_qwen4_exp_config_normalizes_layer_and_ple_geometry, test_qwen4_exp_ple_offload_default, test_qwen4_exp_flat_config_preserves_text_rope_parameters`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +251/-179 (430 lines); hunks: -23,6 +23,7; -31,12 +32,13; symbols: _nth_prime_after, quantize_ple_embedding_rows, Qwen4ExpNGramEmbedding, __init__
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +34/-63 (97 lines); hunks: -23,7 +23,6; -37,6 +36,10; symbols: load_kv_cache_scales, _start_ple_prefetch, forward, _copy_ple_shard
  - `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +12/-0 (12 lines); hunks: -22,6 +22,8; -55,6 +57,7 @@ def __init__(; symbols: __init__
  - `test/runtime/test_qwen4_exp.py` modified +588/-20 (608 lines); hunks: -20,10 +20,16; -34,6 +40,7; symbols: test_qwen4_exp_config_normalizes_layer_and_ple_geometry, test_qwen4_exp_ple_offload_default, test_qwen4_exp_flat_config_preserves_text_rope_parameters, _ple_layer_stub
  - `test/runtime/test_qwen4_exp_ple_prefetch_timing.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: _RecordingPLE, __init__, start_prefetch, _RecordingLayer
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/qwen4_exp_ple.py
@@ -23,6 +23,7 @@
+from typing import NamedTuple
@@ -31,12 +32,13 @@
+    ple_page_gather_pair,
+    prepare_ngram_reciprocals,
-from tokenspeed.runtime.distributed.comm_ops import all_reduce
@@ -57,12 +59,15 @@
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -23,7 +23,6 @@
-import math
@@ -37,6 +36,10 @@
+from tokenspeed.runtime.execution.breakable_cuda_graph import (
+    BreakableCapture,
+    current_forward_ctx,
+)
diff -- python/tokenspeed/runtime/configs/qwen4_exp_config.py
@@ -22,6 +22,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +251/-179; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +34/-63; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +12/-0
  - tests: `test/runtime/test_qwen4_exp.py` modified +588/-20; `test/runtime/test_qwen4_exp_ple_prefetch_timing.py` added +130/-0
- Risk and verification: The diff ships test coverage in `test/runtime/test_hyperconnection_kernel_boundary.py`, `test/runtime/test_ple_global_lookup.py`, `test/runtime/test_ple_optimization_perf.py`, `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1797 - feat(attention): let Qwen4-Exp's PLE and QSA indexer take a replacement pool

- Link: https://github.com/lightseekorg/tokenspeed/pull/1797
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `test/runtime/test_qwen4_exp_ple_backend.py`; associated commits `b4f5fc883db6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +57/-65, 265 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +4/-2 (6 lines); hunks: -150,8 +150,6 @@ def _cache_fields(; -164,6 +162,10 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: _cache_fields, validate_cache_pool, _publish_cache_pool, _block_rows, touching `_cache_fields, validate_cache_pool, _publish_cache_pool`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +0/-5 (5 lines); hunks: -202,11 +202,6 @@ def _qsa_fields(; symbols: _qsa_fields, backends_accept_pool_replacement, workspace_bytes, touching `_qsa_fields, backends_accept_pool_replacement, workspace_bytes`; `test/runtime/test_qwen4_exp_ple_backend.py` modified +17/-5 (22 lines); hunks: -94,17 +94,29 @@ def backend():; symbols: backend, test_ple_rebind_rejection_preserves_verify_workspace, test_ple_rebind_rebuilds_the_commit_tables_on_the_new_arena, test_ple_invalid_fields_do_not_publish_a_pool, touching `backend, test_ple_rebind_rejection_preserves_verify_workspace, test_ple_rebind_rebuilds_the_commit_tables_on_the_new_arena`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +4/-2 (6 lines); hunks: -150,8 +150,6 @@ def _cache_fields(; -164,6 +162,10 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: _cache_fields, validate_cache_pool, _publish_cache_pool, _block_rows
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +0/-5 (5 lines); hunks: -202,11 +202,6 @@ def _qsa_fields(; symbols: _qsa_fields, backends_accept_pool_replacement, workspace_bytes
  - `test/runtime/test_qwen4_exp_ple_backend.py` modified +17/-5 (22 lines); hunks: -94,17 +94,29 @@ def backend():; symbols: backend, test_ple_rebind_rejection_preserves_verify_workspace, test_ple_rebind_rebuilds_the_commit_tables_on_the_new_arena, test_ple_invalid_fields_do_not_publish_a_pool
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py
@@ -150,8 +150,6 @@ def _cache_fields(
-        if self.cache_pool is not None and self.cache_pool is not cache_pool:
-            raise RuntimeError("PLE backend cannot be rebound to another cache pool")
@@ -164,6 +162,10 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:
+        # The commit tables point into the old arena; preallocation rebuilds them.
+        self._ple_verify_tables = None
+        self._ple_commit_rows = None
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py
@@ -202,11 +202,6 @@ def _qsa_fields(
-    @override
-    def backends_accept_pool_replacement(self) -> bool:
-        """The PLE and QSA indexer children latch their pool at construction."""
-        return False
diff -- test/runtime/test_qwen4_exp_ple_backend.py
@@ -94,17 +94,29 @@ def backend():
-def test_ple_rebind_rejection_preserves_verify_workspace(backend):
+def test_ple_rebind_rebuilds_the_commit_tables_on_the_new_arena(backend):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +4/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +0/-5
  - tests: `test/runtime/test_qwen4_exp_ple_backend.py` modified +17/-5
- Risk and verification: The diff ships test coverage in `test/runtime/test_cudagraph_probe_arena.py`, `test/runtime/test_qsa_backend.py`, `test/runtime/test_qwen4_exp_ple_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1783 - feat(qwen4-exp): enable breakable prefill graphs for variable lengths

- Link: https://github.com/lightseekorg/tokenspeed/pull/1783
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py`, `test/runtime/execution/test_qwen4_exp_prefill_graph.py`, `test/runtime/test_qwen4_exp.py`; associated commits `7d3868c29bfc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +694/-75, 1085 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +3/-3 (6 lines); hunks: -82,9 +82,9 @@ class Qwen4ExpPLEBackend(AttentionBackend):; symbols: Qwen4ExpPLEBackend, __init__, touching `Qwen4ExpPLEBackend, __init__`; `test/runtime/execution/test_qwen4_exp_prefill_graph.py` added +290/-0 (290 lines); hunks: -0,0 +1,290; symbols: test_ple_break_replays_ragged_rows_and_live_state_pages, Lookup, make_layout, start, touching `test_ple_break_replays_ragged_rows_and_live_state_pages, Lookup, make_layout`; `test/runtime/test_qwen4_exp.py` modified +3/-1 (4 lines); hunks: -2265,7 +2265,9 @@ def test_ngram_ids_anchor_rewrite_matches_legacy(ngram_siz...; symbols: test_ngram_ids_anchor_rewrite_matches_legacy, test_ngram_ids_flat_kernel_matches_legacy, touching `test_ngram_ids_anchor_rewrite_matches_legacy, test_ngram_ids_flat_kernel_matches_legacy`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +3/-3 (6 lines); hunks: -82,9 +82,9 @@ class Qwen4ExpPLEBackend(AttentionBackend):; symbols: Qwen4ExpPLEBackend, __init__
  - `test/runtime/execution/test_qwen4_exp_prefill_graph.py` added +290/-0 (290 lines); hunks: -0,0 +1,290; symbols: test_ple_break_replays_ragged_rows_and_live_state_pages, Lookup, make_layout, start
  - `test/runtime/test_qwen4_exp.py` modified +3/-1 (4 lines); hunks: -2265,7 +2265,9 @@ def test_ngram_ids_anchor_rewrite_matches_legacy(ngram_siz...; symbols: test_ngram_ids_anchor_rewrite_matches_legacy, test_ngram_ids_flat_kernel_matches_legacy
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py
@@ -82,9 +82,9 @@ class Qwen4ExpPLEBackend(AttentionBackend):
-    # Prefill graph buckets pad tokens; PLE's request-shaped updates must stay
-    # eager so padding cannot advance n-gram or short-convolution state.
-    cuda_graph_support = CudaGraphSupport(prefill_graph=False)
+    # The PLE layer's break runs request-shaped state updates eagerly, using
+    # live query lengths to exclude padded rows from state writes.
+    cuda_graph_support = CudaGraphSupport(prefill_graph=True)
diff -- test/runtime/execution/test_qwen4_exp_prefill_graph.py
@@ -0,0 +1,290 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/test_qwen4_exp.py
@@ -2265,7 +2265,9 @@ def test_ngram_ids_anchor_rewrite_matches_legacy(ngram_size) -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +3/-3
  - tests: `test/runtime/execution/test_qwen4_exp_prefill_graph.py` added +290/-0; `test/runtime/test_qwen4_exp.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `test/runtime/execution/test_qwen4_exp_prefill_graph.py`, `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2223 - feat(amd): enable Qwen3.8-Flash-Next MXFP4 TP2 on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/2223
- Status/date: merged / 2026-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `test/runtime/test_qwen4_exp.py`; associated commits `379fa0086425`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +604/-28, 783 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +19/-3 (22 lines); hunks: -39,7 +39,10; -52,8 +55,21; symbols: _resolve_mtp_quant_config, touching `_resolve_mtp_quant_config`; `test/runtime/test_qwen4_exp.py` modified +22/-0 (22 lines); hunks: -96,6 +96,7; -162,6 +163,27 @@ def test_qwen4_exp_nextn_preserves_quantized_mtp_config() -...; symbols: test_qwen4_exp_nextn_preserves_quantized_mtp_config, test_qwen4_exp_nextn_drops_quark_quantization_for_excluded_mtp, test_qwen4_exp_gdn_norm_uses_sigmoid_output_gate, touching `test_qwen4_exp_nextn_preserves_quantized_mtp_config, test_qwen4_exp_nextn_drops_quark_quantization_for_excluded_mtp, test_qwen4_exp_gdn_norm_uses_sigmoid_output_gate`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +19/-3 (22 lines); hunks: -39,7 +39,10; -52,8 +55,21; symbols: _resolve_mtp_quant_config
  - `test/runtime/test_qwen4_exp.py` modified +22/-0 (22 lines); hunks: -96,6 +96,7; -162,6 +163,27 @@ def test_qwen4_exp_nextn_preserves_quantized_mtp_config() -...; symbols: test_qwen4_exp_nextn_preserves_quantized_mtp_config, test_qwen4_exp_nextn_drops_quark_quantization_for_excluded_mtp, test_qwen4_exp_gdn_norm_uses_sigmoid_output_gate
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp_nextn.py
@@ -39,7 +39,10 @@
-from tokenspeed.runtime.layers.quantization.utils import should_exclude_quant_module
+from tokenspeed.runtime.layers.quantization.utils import (
+    should_exclude_quant_module,
+    should_ignore_quant_layer,
+)
@@ -52,8 +55,21 @@
diff -- test/runtime/test_qwen4_exp.py
@@ -96,6 +96,7 @@
+from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
@@ -162,6 +163,27 @@ def test_qwen4_exp_nextn_preserves_quantized_mtp_config() -> None:
+def test_qwen4_exp_nextn_drops_quark_quantization_for_excluded_mtp() -> None:
+    mtp_linear_modules = [
+        f"mtp.layers.0.{module}"
+        for module in (
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +19/-3
  - tests: `test/runtime/test_qwen4_exp.py` modified +22/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2726 - fix(cache): share Qwen4-Exp PLE state planes under FP8 KV

- Link: https://github.com/lightseekorg/tokenspeed/pull/2726
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `test/runtime/test_qwen4_exp.py`; associated commits `78f9dc00a20e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +595/-44, 774 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +83/-8 (91 lines); hunks: -23,13 +23,15; -42,9 +44,13; symbols: _own_planes, Qwen4ExpRecipe, groups, _stage_cache_windows, touching `_own_planes, Qwen4ExpRecipe, groups`; `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +5/-8 (13 lines); hunks: -387,20 +387,13 @@ def _build_verify_tables(self) -> dict:; -416,7 +409,11 @@ def _build_verify_tables(self) -> dict:; symbols: _build_verify_tables, touching `_build_verify_tables`; `test/runtime/test_qwen4_exp.py` modified +88/-0 (88 lines); hunks: -2233,6 +2233,94 @@ def group_pages(max_tokens: int) -> dict[str, int]:; symbols: group_pages, _fp8_kv_qwen4_exp_cache_setup, test_qwen4_exp_ple_state_wider_than_an_fp8_k_page_adds_no_parent_bytes, touching `group_pages, _fp8_kv_qwen4_exp_cache_setup, test_qwen4_exp_ple_state_wider_than_an_fp8_k_page_adds_no_parent_bytes`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +83/-8 (91 lines); hunks: -23,13 +23,15; -42,9 +44,13; symbols: _own_planes, Qwen4ExpRecipe, groups, _stage_cache_windows
  - `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +5/-8 (13 lines); hunks: -387,20 +387,13 @@ def _build_verify_tables(self) -> dict:; -416,7 +409,11 @@ def _build_verify_tables(self) -> dict:; symbols: _build_verify_tables
  - `test/runtime/test_qwen4_exp.py` modified +88/-0 (88 lines); hunks: -2233,6 +2233,94 @@ def group_pages(max_tokens: int) -> dict[str, int]:; symbols: group_pages, _fp8_kv_qwen4_exp_cache_setup, test_qwen4_exp_ple_state_wider_than_an_fp8_k_page_adds_no_parent_bytes
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py
@@ -23,13 +23,15 @@
+from collections.abc import Sequence
+from tokenspeed.runtime.distributed.pp_stage import pp_target_cache_windows
@@ -42,9 +44,13 @@
+from tokenspeed.runtime.layers.attention.kv_cache.recipes.ownership import (
+    pipeline_cache_ownership,
+)
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py
@@ -387,20 +387,13 @@ def _build_verify_tables(self) -> dict:
-        conv_dst_stride = row_stride_i32(conv_fields[0])
-            if row_stride_i32(field) != conv_dst_stride:
-                raise RuntimeError(
-                    f"PLE layer {layer} convolution page stride "
-                    f"{row_stride_i32(field)} must match layer "
-                    f"{self._conv_field_ids[0]} {conv_dst_stride}"
diff -- test/runtime/test_qwen4_exp.py
@@ -2233,6 +2233,94 @@ def group_pages(max_tokens: int) -> dict[str, int]:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +83/-8; `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +5/-8
  - tests: `test/runtime/test_qwen4_exp.py` modified +88/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3001 - fix(qwen4): align MTP with the target LM-head layout

- Link: https://github.com/lightseekorg/tokenspeed/pull/3001
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `test/runtime/test_qwen4_exp.py`; associated commits `4ab777654bcd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +134/-28, 230 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +8/-8 (16 lines); hunks: -81,7 +81,7 @@ def _mtp_index_sharing_enabled(config) -> bool:; -94,9 +94,9 @@ def _build_mtp_lm_head(config, mapping: Mapping, quant_config,...; symbols: _mtp_index_sharing_enabled, _build_mtp_lm_head, __init__, get_hot_token_id, touching `_mtp_index_sharing_enabled, _build_mtp_lm_head, __init__`; `test/runtime/test_qwen4_exp.py` modified +126/-20 (146 lines); hunks: -33,10 +33,12; -45,6 +47,7; symbols: test_qwen4_exp_qsa_select_slots_matches_reference, test_qwen4_exp_nextn_head_matches_attention_dp_layout, _EmbeddingOnlyDraft, __init__, touching `test_qwen4_exp_qsa_select_slots_matches_reference, test_qwen4_exp_nextn_head_matches_attention_dp_layout, _EmbeddingOnlyDraft`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +8/-8 (16 lines); hunks: -81,7 +81,7 @@ def _mtp_index_sharing_enabled(config) -> bool:; -94,9 +94,9 @@ def _build_mtp_lm_head(config, mapping: Mapping, quant_config,...; symbols: _mtp_index_sharing_enabled, _build_mtp_lm_head, __init__, get_hot_token_id
  - `test/runtime/test_qwen4_exp.py` modified +126/-20 (146 lines); hunks: -33,10 +33,12; -45,6 +47,7; symbols: test_qwen4_exp_qsa_select_slots_matches_reference, test_qwen4_exp_nextn_head_matches_attention_dp_layout, _EmbeddingOnlyDraft, __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp_nextn.py
@@ -81,7 +81,7 @@ def _mtp_index_sharing_enabled(config) -> bool:
-    if mapping.attn.has_dp:
+    if mapping.attn.has_dp and not mapping.lm_head.has_tp:
@@ -94,9 +94,9 @@ def _build_mtp_lm_head(config, mapping: Mapping, quant_config, prefix: str):
-        tp_rank=mapping.attn.tp_rank,
-        tp_size=mapping.attn.tp_size,
-        tp_group=mapping.attn.tp_group,
diff -- test/runtime/test_qwen4_exp.py
@@ -33,10 +33,12 @@
+from transformers import PretrainedConfig
+import tokenspeed.runtime.layers.logits_processor as logits_module
@@ -45,6 +47,7 @@
+from tokenspeed.runtime.execution.factory import _check_shared_head_layout
@@ -100,6 +103,7 @@
+from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +8/-8
  - tests: `test/runtime/test_qwen4_exp.py` modified +126/-20
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3004 - fix(qwen4): align hyper-connection residual rows with attention TP

- Link: https://github.com/lightseekorg/tokenspeed/pull/3004
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp.py`, `test/runtime/test_qwen4_exp.py`; associated commits `01d5e23979ff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +129/-3, 179 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp.py` modified +6/-1 (7 lines); hunks: -246,8 +246,13 @@ def _finish_attention(; symbols: _finish_attention, touching `_finish_attention`; `test/runtime/test_qwen4_exp.py` modified +113/-0 (113 lines); hunks: -35,6 +35,7; -45,6 +46,7; symbols: test_ple_host_table_skips_device_allocation, _HyperConnectionAttentionTail, __init__, test_hyperconnection_attention_residual_rows, touching `test_ple_host_table_skips_device_allocation, _HyperConnectionAttentionTail, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +6/-1 (7 lines); hunks: -246,8 +246,13 @@ def _finish_attention(; symbols: _finish_attention
  - `test/runtime/test_qwen4_exp.py` modified +113/-0 (113 lines); hunks: -35,6 +35,7; -45,6 +46,7; symbols: test_ple_host_table_skips_device_allocation, _HyperConnectionAttentionTail, __init__, test_hyperconnection_attention_residual_rows
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -246,8 +246,13 @@ def _finish_attention(
+            residual = residuals[0]
+            if self.comm_manager.needs_pre_attn_all_gather():
+                # mix() ran on the gathered rows, but post_attn_comm expects
+                # the residual in the previous layer's scattered layout.
+                residual = self.comm_manager.slice_scattered_rows(residual, ctx)
-                attention_output, residuals[0], ctx
diff -- test/runtime/test_qwen4_exp.py
@@ -35,6 +35,7 @@
+import tokenspeed.runtime.distributed.comm_manager as comm_module
@@ -45,6 +46,7 @@
+from tokenspeed.runtime.distributed.comm_manager import CommManager
@@ -124,6 +126,7 @@
+    _Qwen4ExpDecoderMixin,
@@ -3889,3 +3892,113 @@ def test_ple_host_table_skips_device_allocation(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp.py` modified +6/-1
  - tests: `test/runtime/test_qwen4_exp.py` modified +113/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3009 - fix(qwen4): share the complete target LM head with the draft

- Link: https://github.com/lightseekorg/tokenspeed/pull/3009
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `test/runtime/test_qwen4_exp.py`; associated commits `66254707a0be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +75/-0, 89 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +10/-0 (10 lines); hunks: -236,6 +236,16 @@ def get_hot_token_id(self):; symbols: get_hot_token_id, get_embed_and_head, set_embed_and_head_module, set_embed_and_head, touching `get_hot_token_id, get_embed_and_head, set_embed_and_head_module`; `test/runtime/test_qwen4_exp.py` modified +65/-0 (65 lines); hunks: -3894,6 +3894,71 @@ def test_ple_host_table_skips_device_allocation(; symbols: test_ple_host_table_skips_device_allocation, _SharedHeadDraftTransformer, __init__, test_qwen4_exp_nextn_shares_unquantized_target_head, touching `test_ple_host_table_skips_device_allocation, _SharedHeadDraftTransformer, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +10/-0 (10 lines); hunks: -236,6 +236,16 @@ def get_hot_token_id(self):; symbols: get_hot_token_id, get_embed_and_head, set_embed_and_head_module, set_embed_and_head
  - `test/runtime/test_qwen4_exp.py` modified +65/-0 (65 lines); hunks: -3894,6 +3894,71 @@ def test_ple_host_table_skips_device_allocation(; symbols: test_ple_host_table_skips_device_allocation, _SharedHeadDraftTransformer, __init__, test_qwen4_exp_nextn_shares_unquantized_target_head
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp_nextn.py
@@ -236,6 +236,16 @@ def get_hot_token_id(self):
+    def set_embed_and_head_module(
+        self, embed: torch.Tensor, lm_head: nn.Module
+    ) -> None:
+        """Share the target head's weights, quantization method and scales together."""
+        del self.model.embed_tokens.weight
+        self.model.embed_tokens.weight = embed
diff -- test/runtime/test_qwen4_exp.py
@@ -3894,6 +3894,71 @@ def test_ple_host_table_skips_device_allocation(
+class _SharedHeadDraftTransformer(torch.nn.Module):
+    """CPU substitute for the GPU transformer; head construction remains real."""
+    def __init__(self, config, mapping, quant_config, prefix):
+        super().__init__()
+        self.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)
+        self.qsa_indexers = []
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +10/-0
  - tests: `test/runtime/test_qwen4_exp.py` modified +65/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2662 - feat(monokernel): opt-in decode monokernels on gfx950 for Qwen3.8-Flash-Next-Quark-MXFP4

- Link: https://github.com/lightseekorg/tokenspeed/pull/2662
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py`, `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` and 35 files; associated commits `bcd94c1f7294`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 72 files, +16356/-51, 16855 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` added +753/-0 (753 lines); hunks: -0,0 +1,753; symbols: Qwen4ExpMonokernelState, __init__, start_step, draft_lengths, touching `Qwen4ExpMonokernelState, __init__, start_step`; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +81/-3 (84 lines); hunks: -28,6 +28,13; -49,6 +56,10; symbols: forward, Qwen4ExpMonokernelDraftAttentionDecoderLayer, Qwen4ExpDraftModel, _decode_monokernel, touching `forward, Qwen4ExpMonokernelDraftAttentionDecoderLayer, Qwen4ExpDraftModel`; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +76/-0 (76 lines); hunks: -1002,6 +1002,82 @@ def start_prefetch(self, input_ids: torch.Tensor, ctx: Fo...; symbols: start_prefetch, fused_operands, forward, touching `start_prefetch, fused_operands, forward`; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +60/-4 (64 lines); hunks: -63,6 +63,7; -75,6 +76,11; symbols: _uses_sparse_moe, _uses_attention_output_gate, prefetches_ple, _init_qwen4_exp_extensions, touching `_uses_sparse_moe, _uses_attention_output_gate, prefetches_ple`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` added +753/-0 (753 lines); hunks: -0,0 +1,753; symbols: Qwen4ExpMonokernelState, __init__, start_step, draft_lengths
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +81/-3 (84 lines); hunks: -28,6 +28,13; -49,6 +56,10; symbols: forward, Qwen4ExpMonokernelDraftAttentionDecoderLayer, Qwen4ExpDraftModel, _decode_monokernel
  - `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +76/-0 (76 lines); hunks: -1002,6 +1002,82 @@ def start_prefetch(self, input_ids: torch.Tensor, ctx: Fo...; symbols: start_prefetch, fused_operands, forward
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +60/-4 (64 lines); hunks: -63,6 +63,7; -75,6 +76,11; symbols: _uses_sparse_moe, _uses_attention_output_gate, prefetches_ple, _init_qwen4_exp_extensions
  - `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` modified +12/-0 (12 lines); hunks: -254,6 +254,18 @@ def _full_attn_backend(self) -> AttentionBackend:; symbols: _full_attn_backend, has_linear_attn, linear_attn_backend, advance_draft_forward_metadata
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp_monokernel.py
@@ -0,0 +1,753 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/qwen4_exp_nextn.py
@@ -28,6 +28,13 @@
+from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import (
+    qwen4_exp_mtp_fuse_inputs,
+    select_qwen4_exp_mtp_fuse_inputs_kernel,
+)
+from tokenspeed_kernel.ops.model.qwen4_exp.monokernel.triton import (
+    MTP_FUSE_INPUTS_MAX_ROWS,
diff -- python/tokenspeed/runtime/layers/qwen4_exp_ple.py
@@ -1002,6 +1002,82 @@ def start_prefetch(self, input_ids: torch.Tensor, ctx: ForwardContext) -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` added +753/-0; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +81/-3; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +76/-0; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +60/-4; `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` modified +12/-0; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +5/-0
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` added +1343/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2926 - perf(gdn): capture Qwen4-Exp GDN layers inside prefill graphs

- Link: https://github.com/lightseekorg/tokenspeed/pull/2926
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py`; associated commits `2a5deee14aa2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +1188/-111, 1815 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` modified +23/-1 (24 lines); hunks: -223,11 +223,33 @@ def configure_runtime(self, **kwargs) -> None:; symbols: configure_runtime, init_prefill_graph_state, register_step_counter, admits_prefill_graph, touching `configure_runtime, init_prefill_graph_state, register_step_counter`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` modified +23/-1 (24 lines); hunks: -223,11 +223,33 @@ def configure_runtime(self, **kwargs) -> None:; symbols: configure_runtime, init_prefill_graph_state, register_step_counter, admits_prefill_graph
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py
@@ -223,11 +223,33 @@ def configure_runtime(self, **kwargs) -> None:
-        self._full_attn_backend.init_prefill_graph_state(max_num_tokens, max_bs)
+        # A hybrid child also resets its GDN child's retained capacity metadata;
+        # PLE and the QSA indexer keep their breaks and retain nothing.
+        self.attention_backend.init_prefill_graph_state(max_num_tokens, max_bs)
+        # Kept here as well: the prefill graph reads the root's counter to
+        # keep layerwise transfer on the ordinary route.
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py` modified +23/-1
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3144 - fix(test): pass rows_aligned in the Qwen4 exp delta-layer replay test

- Link: https://github.com/lightseekorg/tokenspeed/pull/3144
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py`; associated commits `329263992458`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-0, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +3/-0 (3 lines); hunks: -758,6 +758,9 @@ def test_delta_layer_verify_equals_decode_steps(requests, ch...; symbols: test_delta_layer_verify_equals_decode_steps, touching `test_delta_layer_verify_equals_decode_steps`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +3/-0 (3 lines); hunks: -758,6 +758,9 @@ def test_delta_layer_verify_equals_decode_steps(requests, ch...; symbols: test_delta_layer_verify_equals_decode_steps
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py
@@ -758,6 +758,9 @@ def test_delta_layer_verify_equals_decode_steps(requests, chain, with_ple):
+        # The pool is one fresh allocation, and its row stride is a multiple of
+        # 16 bytes.
+        rows_aligned=True,
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3176 - fix(qwen4-exp): keep an FP8 checkpoint's PLE table in FP8 by default

- Link: https://github.com/lightseekorg/tokenspeed/pull/3176
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `test/runtime/test_qwen4_exp.py`; associated commits `92d31ce70f3c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +249/-57, 443 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +30/-8 (38 lines); hunks: -108,6 +108,29 @@ def _nth_prime_after(start: int, count: int) -> int:; -123,6 +146,7 @@ def __init__(; symbols: _nth_prime_after, _ngram_table_storage_dtype, Qwen4ExpNGramEmbedding, __init__, touching `_nth_prime_after, _ngram_table_storage_dtype, Qwen4ExpNGramEmbedding`; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +4/-2 (6 lines); hunks: -83,8 +83,10 @@ def __init__(; symbols: __init__, touching `__init__`; `test/runtime/test_qwen4_exp.py` modified +185/-45 (230 lines); hunks: -108,6 +108,7; -3598,6 +3599,182 @@ def test_ple_prequantized_checkpoint_scale_is_applied(; symbols: test_ple_prequantized_checkpoint_scale_is_applied, _checkpoint_quant_config, _tiny_ple_config, test_ple_table_storage_follows_checkpoint, touching `test_ple_prequantized_checkpoint_scale_is_applied, _checkpoint_quant_config, _tiny_ple_config`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +30/-8 (38 lines); hunks: -108,6 +108,29 @@ def _nth_prime_after(start: int, count: int) -> int:; -123,6 +146,7 @@ def __init__(; symbols: _nth_prime_after, _ngram_table_storage_dtype, Qwen4ExpNGramEmbedding, __init__
  - `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +4/-2 (6 lines); hunks: -83,8 +83,10 @@ def __init__(; symbols: __init__
  - `test/runtime/test_qwen4_exp.py` modified +185/-45 (230 lines); hunks: -108,6 +108,7; -3598,6 +3599,182 @@ def test_ple_prequantized_checkpoint_scale_is_applied(; symbols: test_ple_prequantized_checkpoint_scale_is_applied, _checkpoint_quant_config, _tiny_ple_config, test_ple_table_storage_follows_checkpoint
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/qwen4_exp_ple.py
@@ -108,6 +108,29 @@ def _nth_prime_after(start: int, count: int) -> int:
+def _ngram_table_storage_dtype(
+    ple_embed_dtype: str | None,
+    quant_config: QuantizationConfig | None,
+    table_prefix: str,
+) -> torch.dtype | None:
+    """Storage dtype of the n-gram table; ``None`` stores the compute dtype.
diff -- python/tokenspeed/runtime/configs/qwen4_exp_config.py
@@ -83,8 +83,10 @@ def __init__(
-        # model dtype; "float8_e4m3fn" stores the table in FP8 with online
-        # per-row quantization at load time (halves the table's memory).
+        # checkpoint's format: FP8 when its quantization config lists the
+        # table as FP8, the model dtype otherwise. "float8_e4m3fn" always
+        # stores FP8 (half the memory of BF16), quantizing a 16-bit table per
+        # row at load time.
diff -- test/runtime/test_qwen4_exp.py
@@ -108,6 +108,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +30/-8; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +4/-2
  - tests: `test/runtime/test_qwen4_exp.py` modified +185/-45
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3208 - feat(moe): support Qwen4 MXFP4 MegaMoE with DeepGEMM

- Link: https://github.com/lightseekorg/tokenspeed/pull/3208
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `test/runtime/test_qwen4_exp.py`; associated commits `5cfb9716a3fc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +642/-10, 814 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp.py` modified +9/-0 (9 lines); hunks: -68,6 +68,7; -85,6 +86,12 @@ def _qwen4_exp_uses_sigmoid_output_gate(config: Qwen4ExpTextC...; symbols: _qwen4_exp_uses_sigmoid_output_gate, _warmup_qwen4_moe, _qwen4_exp_uses_sparse_moe, load_weights, touching `_qwen4_exp_uses_sigmoid_output_gate, _warmup_qwen4_moe, _qwen4_exp_uses_sparse_moe`; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +8/-0 (8 lines); hunks: -46,6 +46,7; -54,6 +55,7; symbols: _resolve_mtp_quant_config, get_hot_token_id, post_quant_warmup, touching `_resolve_mtp_quant_config, get_hot_token_id, post_quant_warmup`; `test/runtime/test_qwen4_exp.py` modified +8/-3 (11 lines); hunks: -179,7 +179,7 @@ def test_qwen4_exp_nextn_preserves_quantized_mtp_config() ->...; -193,10 +193,15 @@ def test_qwen4_exp_nextn_drops_quark_quantization_for_excl...; symbols: test_qwen4_exp_nextn_preserves_quantized_mtp_config, test_qwen4_exp_nextn_drops_quark_quantization_for_excluded_mtp, test_qwen4_exp_nextn_resolves_mtp_linear_exclusions, touching `test_qwen4_exp_nextn_preserves_quantized_mtp_config, test_qwen4_exp_nextn_drops_quark_quantization_for_excluded_mtp, test_qwen4_exp_nextn_resolves_mtp_linear_exclusions`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +9/-0 (9 lines); hunks: -68,6 +68,7; -85,6 +86,12 @@ def _qwen4_exp_uses_sigmoid_output_gate(config: Qwen4ExpTextC...; symbols: _qwen4_exp_uses_sigmoid_output_gate, _warmup_qwen4_moe, _qwen4_exp_uses_sparse_moe, load_weights
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +8/-0 (8 lines); hunks: -46,6 +46,7; -54,6 +55,7; symbols: _resolve_mtp_quant_config, get_hot_token_id, post_quant_warmup
  - `test/runtime/test_qwen4_exp.py` modified +8/-3 (11 lines); hunks: -179,7 +179,7 @@ def test_qwen4_exp_nextn_preserves_quantized_mtp_config() ->...; -193,10 +193,15 @@ def test_qwen4_exp_nextn_drops_quark_quantization_for_excl...; symbols: test_qwen4_exp_nextn_preserves_quantized_mtp_config, test_qwen4_exp_nextn_drops_quark_quantization_for_excluded_mtp, test_qwen4_exp_nextn_resolves_mtp_linear_exclusions
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -68,6 +68,7 @@
+from tokenspeed.runtime.models.qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
@@ -85,6 +86,12 @@ def _qwen4_exp_uses_sigmoid_output_gate(config: Qwen4ExpTextConfig) -> bool:
+def _warmup_qwen4_moe(model: nn.Module) -> None:
+    for module in model.modules():
+        if isinstance(module, Qwen3_5MoeSparseMoeBlock):
+            module.warmup()
diff -- python/tokenspeed/runtime/models/qwen4_exp_nextn.py
@@ -46,6 +46,7 @@
+from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
@@ -54,6 +55,7 @@
+    _warmup_qwen4_moe,
@@ -70,6 +72,11 @@ def _resolve_mtp_quant_config(
+    if (
+        not isinstance(quant_config, Mxfp4Config)
diff -- test/runtime/test_qwen4_exp.py
@@ -179,7 +179,7 @@ def test_qwen4_exp_nextn_preserves_quantized_mtp_config() -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp.py` modified +9/-0; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +8/-0
  - tests: `test/runtime/test_qwen4_exp.py` modified +8/-3
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3437 - perf(spec): split Qwen4-Exp MTP extend rounds and drop the step-0 graphs

- Link: https://github.com/lightseekorg/tokenspeed/pull/3437
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`; associated commits `e42bfdcf4a6b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +571/-1073, 2651 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +45/-7 (52 lines); hunks: -155,6 +155,24 @@ def _attn(; -205,13 +223,6 @@ class Qwen4ExpForCausalLMNextN(nn.Module):; symbols: _attn, write_kv, forward, Qwen4ExpForCausalLMNextN, touching `_attn, write_kv, forward`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +45/-7 (52 lines); hunks: -155,6 +155,24 @@ def _attn(; -205,13 +223,6 @@ class Qwen4ExpForCausalLMNextN(nn.Module):; symbols: _attn, write_kv, forward, Qwen4ExpForCausalLMNextN
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp_nextn.py
@@ -155,6 +155,24 @@ def _attn(
+    def write_kv(
+        self,
+        positions: torch.Tensor,
+        hidden_states: torch.Tensor,
+        input_ids: torch.Tensor,
+        locations: tuple[torch.Tensor, ...],
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +45/-7
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3389 - feat(cache): enable FlatKV by default for Qwen4-Exp

- Link: https://github.com/lightseekorg/tokenspeed/pull/3389
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `test/runtime/test_qwen4_exp.py`, `test/runtime/test_qwen4_exp_cache_without_gdn.py`; associated commits `25872a5ca0ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +2928/-495, 5058 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +120/-0 (120 lines); hunks: -50,7 +50,9; -112,6 +114,122 @@ def max_padding_fraction(self) -> float:; symbols: max_padding_fraction, _flat_kv, _num_state_groups, _flat_groups, touching `max_padding_fraction, _flat_kv, _num_state_groups`; `test/runtime/test_qwen4_exp_cache_without_gdn.py` modified +183/-1 (184 lines); hunks: -20,17 +20,33; -41,7 +57,10; symbols: _recipe, test_qwen4_zero_index_width_keeps_geometry_validation, _flat_kv_recipe, _flat_kv_pool, touching `_recipe, test_qwen4_zero_index_width_keeps_geometry_validation, _flat_kv_recipe`; `test/runtime/test_qwen4_exp.py` modified +20/-57 (77 lines); hunks: -24,6 +24,10; -56,9 +60,6; symbols: test_hyperconnection_fused_projection_matches_split_checkpoint_weights, test_qwen4_exp_qsa_rejects_invalid_kernel_page_size, _qsa_router, _qsa_root, touching `test_hyperconnection_fused_projection_matches_split_checkpoint_weights, test_qwen4_exp_qsa_rejects_invalid_kernel_page_size, _qsa_router`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +120/-0 (120 lines); hunks: -50,7 +50,9; -112,6 +114,122 @@ def max_padding_fraction(self) -> float:; symbols: max_padding_fraction, _flat_kv, _num_state_groups, _flat_groups
  - `test/runtime/test_qwen4_exp_cache_without_gdn.py` modified +183/-1 (184 lines); hunks: -20,17 +20,33; -41,7 +57,10; symbols: _recipe, test_qwen4_zero_index_width_keeps_geometry_validation, _flat_kv_recipe, _flat_kv_pool
  - `test/runtime/test_qwen4_exp.py` modified +20/-57 (77 lines); hunks: -24,6 +24,10; -56,9 +60,6; symbols: test_hyperconnection_fused_projection_matches_split_checkpoint_weights, test_qwen4_exp_qsa_rejects_invalid_kernel_page_size, _qsa_router, _qsa_root
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py
@@ -50,7 +50,9 @@
+    FLAT_KV_PLANE,
+    CacheLayout,
@@ -112,6 +114,122 @@ def max_padding_fraction(self) -> float:
+    @cached_property
+    def _flat_kv(self) -> bool:
+        """Whether all cache groups share one physical plane."""
diff -- test/runtime/test_qwen4_exp_cache_without_gdn.py
@@ -20,17 +20,33 @@
+import os
+import sys
+sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
+from ci_system.ci_register import register_cuda_ci
+register_cuda_ci(est_time=10, suite="runtime-1gpu")
+from tokenspeed.runtime.distributed.mapping import Mapping
diff -- test/runtime/test_qwen4_exp.py
@@ -24,6 +24,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +120/-0
  - tests: `test/runtime/test_qwen4_exp_cache_without_gdn.py` modified +183/-1; `test/runtime/test_qwen4_exp.py` modified +20/-57
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp_cache_without_gdn.py`, `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3575 - feat(qwen4-exp): use per-tensor FP8 for online PLE quantization

- Link: https://github.com/lightseekorg/tokenspeed/pull/3575
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp_nextn.py`, `test/runtime/test_qwen4_exp.py`; associated commits `697e842eb123`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +335/-295, 975 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp.py` modified +110/-30 (140 lines); hunks: -22,11 +22,14; -49,12 +52,14; symbols: _normalize_checkpoint_name, _copy_ple_shard, _prescan_ple_scale, _load_ple_weight_scale, touching `_normalize_checkpoint_name, _copy_ple_shard, _prescan_ple_scale`; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +20/-19 (39 lines); hunks: -52,6 +52,7; -222,6 +223,7 @@ def __init__(self, config, mapping, quant_config=None, prefi...; symbols: __init__, Qwen4ExpForCausalLMNextN, checkpoint_weight_name_filter, load_weights, touching `__init__, Qwen4ExpForCausalLMNextN, checkpoint_weight_name_filter`; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +0/-2 (2 lines); hunks: -65,7 +65,6; -1229,5 +1228,4 @@ def _write_checkpoints(; symbols: _write_checkpoints, touching `_write_checkpoints`; `test/runtime/test_qwen4_exp.py` modified +82/-104 (186 lines); hunks: -21,6 +21,7; -32,6 +33,7; symbols: test_ple_gate_norm_fused_matches_unfused, test_ple_fp8_quantize_roundtrip, test_ple_fp8_dequant_gather_matches_bf16, _ple_checkpoint_loader_stub, touching `test_ple_gate_norm_fused_matches_unfused, test_ple_fp8_quantize_roundtrip, test_ple_fp8_dequant_gather_matches_bf16`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +110/-30 (140 lines); hunks: -22,11 +22,14; -49,12 +52,14; symbols: _normalize_checkpoint_name, _copy_ple_shard, _prescan_ple_scale, _load_ple_weight_scale
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +20/-19 (39 lines); hunks: -52,6 +52,7; -222,6 +223,7 @@ def __init__(self, config, mapping, quant_config=None, prefi...; symbols: __init__, Qwen4ExpForCausalLMNextN, checkpoint_weight_name_filter, load_weights
  - `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +0/-2 (2 lines); hunks: -65,7 +65,6; -1229,5 +1228,4 @@ def _write_checkpoints(; symbols: _write_checkpoints
  - `test/runtime/test_qwen4_exp.py` modified +82/-104 (186 lines); hunks: -21,6 +21,7; -32,6 +33,7; symbols: test_ple_gate_norm_fused_matches_unfused, test_ple_fp8_quantize_roundtrip, test_ple_fp8_dequant_gather_matches_bf16, _ple_checkpoint_loader_stub
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -22,11 +22,14 @@
+import json
-from collections.abc import Iterable
+from collections.abc import Callable, Iterable
+from pathlib import Path
+from safetensors import safe_open
@@ -49,12 +52,14 @@
diff -- python/tokenspeed/runtime/models/qwen4_exp_nextn.py
@@ -52,6 +52,7 @@
+from tokenspeed.runtime.model_loader.weight_utils import bind_checkpoint_dir
@@ -222,6 +223,7 @@ def __init__(self, config, mapping, quant_config=None, prefix: str = ""):
+    bind_checkpoint_dir = bind_checkpoint_dir
@@ -234,6 +236,7 @@ def __init__(
+        self._checkpoint_dir: str | None = None
@@ -460,31 +463,29 @@ def checkpoint_weight_name_filter(self, name: str) -> bool:
diff -- python/tokenspeed/runtime/layers/qwen4_exp_ple.py
@@ -65,7 +65,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp.py` modified +110/-30; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +20/-19; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +0/-2
  - tests: `test/runtime/test_qwen4_exp.py` modified +82/-104
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3564 - feat(cache): pack FlatKV per Qwen4-Exp pipeline stage

- Link: https://github.com/lightseekorg/tokenspeed/pull/3564
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `test/runtime/test_qwen4_exp_cache_without_gdn.py`; associated commits `23d32440b560`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +309/-70, 574 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +77/-34 (111 lines); hunks: -54,6 +54,7; -65,6 +66,7; symbols: max_padding_fraction, _flat_kv, _num_state_groups, _flat_groups, touching `max_padding_fraction, _flat_kv, _num_state_groups`; `test/runtime/test_qwen4_exp_cache_without_gdn.py` modified +13/-9 (22 lines); hunks: -91,6 +91,8 @@ def _recipe(; -411,7 +413,7 @@ def _flat_kv_recipe() -> Qwen4ExpRecipe:; symbols: _recipe, _flat_kv_recipe, test_flat_kv_rejects_a_stride_that_is_not_whole_atom_pages, test_flat_kv_rejects_pipeline_parallelism, touching `_recipe, _flat_kv_recipe, test_flat_kv_rejects_a_stride_that_is_not_whole_atom_pages`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +77/-34 (111 lines); hunks: -54,6 +54,7; -65,6 +66,7; symbols: max_padding_fraction, _flat_kv, _num_state_groups, _flat_groups
  - `test/runtime/test_qwen4_exp_cache_without_gdn.py` modified +13/-9 (22 lines); hunks: -91,6 +91,8 @@ def _recipe(; -411,7 +413,7 @@ def _flat_kv_recipe() -> Qwen4ExpRecipe:; symbols: _recipe, _flat_kv_recipe, test_flat_kv_rejects_a_stride_that_is_not_whole_atom_pages, test_flat_kv_rejects_pipeline_parallelism
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py
@@ -54,6 +54,7 @@
+    cache_field_layer_id,
@@ -65,6 +66,7 @@
+from tokenspeed.runtime.utils.common import round_up
@@ -116,14 +118,8 @@ def max_padding_fraction(self) -> float:
-        """Whether all cache groups share one physical plane."""
+        """Whether the cache groups share one physical plane per stage."""
diff -- test/runtime/test_qwen4_exp_cache_without_gdn.py
@@ -91,6 +91,8 @@ def _recipe(
+        num_hidden_layers=len(layer_types),
+        model_profile=None,
@@ -411,7 +413,7 @@ def _flat_kv_recipe() -> Qwen4ExpRecipe:
-    recipe.server_args.mapping = SimpleNamespace(pp_size=1)
+    recipe.server_args.mapping = Mapping(rank=0, world_size=1)
@@ -529,15 +531,17 @@ def test_flat_kv_rejects_a_stride_that_is_not_whole_atom_pages() -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +77/-34
  - tests: `test/runtime/test_qwen4_exp_cache_without_gdn.py` modified +13/-9
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp_cache_without_gdn.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3656 - feat(qwen4-exp): support configurable PLE table layouts and NUMA-aware host allocation

- Link: https://github.com/lightseekorg/tokenspeed/pull/3656
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/qwen4_exp_ple.py`, `python/tokenspeed/runtime/models/qwen4_exp.py`, `test/runtime/test_qwen4_exp.py`; associated commits `67573412bcd6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +460/-39, 893 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp.py` modified +4/-0 (4 lines); hunks: -877,6 +877,10 @@ def checkpoint_shard(original_name, table_name):; symbols: checkpoint_shard, touching `checkpoint_shard`; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +2/-0 (2 lines); hunks: -66,6 +66,7 @@ def __init__(; -88,6 +89,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +1/-0 (1 lines); hunks: -218,6 +218,7 @@ def __init__(; symbols: __init__, touching `__init__`; `test/runtime/test_qwen4_exp.py` modified +52/-3 (55 lines); hunks: -48,7 +48,11; -138,6 +142,7; symbols: _ple_checkpoint_loader_stub, _tiny_ple_config, test_ple_hot_cache_cli_reaches_model_config, test_ple_hot_cache_cli_rejects_targets_without_ple, touching `_ple_checkpoint_loader_stub, _tiny_ple_config, test_ple_hot_cache_cli_reaches_model_config`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +4/-0 (4 lines); hunks: -877,6 +877,10 @@ def checkpoint_shard(original_name, table_name):; symbols: checkpoint_shard
  - `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +2/-0 (2 lines); hunks: -66,6 +66,7 @@ def __init__(; -88,6 +89,7 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +1/-0 (1 lines); hunks: -218,6 +218,7 @@ def __init__(; symbols: __init__
  - `test/runtime/test_qwen4_exp.py` modified +52/-3 (55 lines); hunks: -48,7 +48,11; -138,6 +142,7; symbols: _ple_checkpoint_loader_stub, _tiny_ple_config, test_ple_hot_cache_cli_reaches_model_config, test_ple_hot_cache_cli_rejects_targets_without_ple
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -877,6 +877,10 @@ def checkpoint_shard(original_name, table_name):
+    for embedding in ple_modules.values():
+        table = embedding.lookup.shared_table
+        if table is not None:
+            table.publish()
diff -- python/tokenspeed/runtime/configs/qwen4_exp_config.py
@@ -66,6 +66,7 @@ def __init__(
+        ple_table_layout: str = "global_sharded",
@@ -88,6 +89,7 @@ def __init__(
+        self.ple_table_layout = ple_table_layout
diff -- python/tokenspeed/runtime/layers/qwen4_exp_ple.py
@@ -218,6 +218,7 @@ def __init__(
+            table_layout=config.ple_table_layout,
diff -- test/runtime/test_qwen4_exp.py
@@ -48,7 +48,11 @@
-from tokenspeed.runtime.configs.model_config import AttentionArch, is_qwen4_exp
+from tokenspeed.runtime.configs.model_config import (
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp.py` modified +4/-0; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +2/-0; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +1/-0
  - tests: `test/runtime/test_qwen4_exp.py` modified +52/-3
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3904 - perf(qwen4_exp): monokernel for 8 rows and an FP8 PLE table

- Link: https://github.com/lightseekorg/tokenspeed/pull/3904
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `test/runtime/test_qwen4_exp_monokernel_seam.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/README.md`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/hc.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` and 18 files; associated commits `851080723f6e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +723/-322, 1933 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +109/-48 (157 lines); hunks: -60,10 +60,11; -104,15 +105,19; symbols: Qwen4ExpMonokernelState, __init__, _mxfp4, forward_chain, touching `Qwen4ExpMonokernelState, __init__, _mxfp4`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` modified +117/-130 (247 lines); hunks: -46,7 +46,7; -57,7 +57,7; symbols: delta_plan, qsa_plan, live_plan, touching `delta_plan, qsa_plan, live_plan`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/moe.py` modified +130/-23 (153 lines); hunks: -33,7 +33,7; -86,8 +86,12; symbols: shared_blocks, up_tasks, router_rows, stages, touching `shared_blocks, up_tasks, router_rows`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +93/-13 (106 lines); hunks: -207,6 +207,7 @@ def __init__(self, g, token: int, context: tuple[int, int]):; -310,7 +311,7 @@ def test_delta_layer_matches_tokenspeed_math(ple_context):; symbols: __init__, test_delta_layer_matches_tokenspeed_math, _delta_tensors, test_fp8_ple_table_equals_its_dequantized_bf16_table, touching `__init__, test_delta_layer_matches_tokenspeed_math, _delta_tensors`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +109/-48 (157 lines); hunks: -60,10 +60,11; -104,15 +105,19; symbols: Qwen4ExpMonokernelState, __init__, _mxfp4, forward_chain
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` modified +117/-130 (247 lines); hunks: -46,7 +46,7; -57,7 +57,7; symbols: delta_plan, qsa_plan, live_plan
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/moe.py` modified +130/-23 (153 lines); hunks: -33,7 +33,7; -86,8 +86,12; symbols: shared_blocks, up_tasks, router_rows, stages
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +93/-13 (106 lines); hunks: -207,6 +207,7 @@ def __init__(self, g, token: int, context: tuple[int, int]):; -310,7 +311,7 @@ def test_delta_layer_matches_tokenspeed_math(ple_context):; symbols: __init__, test_delta_layer_matches_tokenspeed_math, _delta_tensors, test_fp8_ple_table_equals_its_dequantized_bf16_table
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/README.md` modified +35/-20 (55 lines); hunks: -1,7 +1,7; -23,7 +23,7 @@ the rules for writing a stage.
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp_monokernel.py
@@ -60,10 +60,11 @@
-The MTP draft's first step (its catch-up over one request's verified rows)
-runs as a chain too. As TokenSpeed's draft narrowing, every row writes its
-K / V, but only the live row (the last accepted token's) runs the rest of the
-layer, so the launch outputs one row.
+The MTP draft's first step (its catch-up over the requests' verified rows)
+runs as two launches. A prefix launch over the verified rows as chains writes
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py
@@ -46,7 +46,7 @@
-from dataclasses import dataclass, replace
+from dataclasses import dataclass
@@ -57,7 +57,7 @@
-from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage
+from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import LAYER_SLOTS, Plan, Stage
@@ -176,34 +176,29 @@ def delta_plan(with_ple: bool, rows: int, chain: int, experts: str) -> Plan:
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/moe.py
@@ -33,7 +33,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +109/-48; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` modified +117/-130; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/moe.py` modified +130/-23; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/README.md` modified +35/-20; `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/qwen4_exp/monokernel/triton.py` modified +29/-14; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/hc.py` modified +25/-9
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +93/-13; `test/runtime/test_qwen4_exp_monokernel_seam.py` modified +16/-13
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py`, `test/runtime/test_qwen4_exp_monokernel_seam.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3957 - monokernel(qwen4_exp): FP8 KV and weights, faster QSA verify stages

- Link: https://github.com/lightseekorg/tokenspeed/pull/3957
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `test/runtime/test_qwen4_exp_monokernel_seam.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/README.md`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/gdn.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` and 14 files; associated commits `f14bc10e1551`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +1318/-256, 2577 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +61/-16 (77 lines); hunks: -91,6 +91,7; -186,6 +187,41 @@ def _bf16_all(projections) -> list[torch.Tensor] | None:; symbols: _bf16_all, _fp8_channel, _dense_all, _mxfp4, touching `_bf16_all, _fp8_channel, _dense_all`; `tokenspeed-kernel/benchmarks/amd/gfx950/qwen4_exp/monokernel/layer_bench.py` added +439/-0 (439 lines); hunks: -0,0 +1,439; symbols: _bf16, _mxfp4, _dense, _mixer, touching `_bf16, _mxfp4, _dense`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/qsa.py` modified +258/-106 (364 lines); hunks: -30,18 +30,23; -51,7 +56,9; symbols: stages, score_groups, touching `stages, score_groups`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +132/-54 (186 lines); hunks: -37,6 +37,7; -62,6 +63,25 @@ def _bf16_weight(rows: int, cols: int, g, scale: float = 0.02...; symbols: _bf16_weight, _dense, _same, _Mixer, touching `_bf16_weight, _dense, _same`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +61/-16 (77 lines); hunks: -91,6 +91,7; -186,6 +187,41 @@ def _bf16_all(projections) -> list[torch.Tensor] | None:; symbols: _bf16_all, _fp8_channel, _dense_all, _mxfp4
  - `tokenspeed-kernel/benchmarks/amd/gfx950/qwen4_exp/monokernel/layer_bench.py` added +439/-0 (439 lines); hunks: -0,0 +1,439; symbols: _bf16, _mxfp4, _dense, _mixer
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/qsa.py` modified +258/-106 (364 lines); hunks: -30,18 +30,23; -51,7 +56,9; symbols: stages, score_groups
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +132/-54 (186 lines); hunks: -37,6 +37,7; -62,6 +63,25 @@ def _bf16_weight(rows: int, cols: int, g, scale: float = 0.02...; symbols: _bf16_weight, _dense, _same, _Mixer
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/weights.py` modified +88/-21 (109 lines); hunks: -302,6 +302,33 @@ def _bf16_weight(; -417,13 +444,18 @@ class DeltaLayerWeights:; symbols: _bf16_weight, _dense_weight, PleWeights, DeltaLayerWeights
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp_monokernel.py
@@ -91,6 +91,7 @@
+from tokenspeed.runtime.layers.dense.w8a8_fp8 import W8A8Fp8LinearMethod
@@ -186,6 +187,41 @@ def _bf16_all(projections) -> list[torch.Tensor] | None:
+def _fp8_channel(proj: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor] | None:
+    """``(E4M3 weight [N, K], FP32 scales [N])`` of a per-channel FP8 linear
+    (``W8A8Fp8LinearMethod`` of an FP8 checkpoint), else None. Its decode
+    rows run the FP8-weight GEMV with 16-bit activations, which the kernel
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/qwen4_exp/monokernel/layer_bench.py
@@ -0,0 +1,439 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/qsa.py
@@ -30,18 +30,23 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +61/-16; `tokenspeed-kernel/benchmarks/amd/gfx950/qwen4_exp/monokernel/layer_bench.py` added +439/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/qsa.py` modified +258/-106; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/weights.py` modified +88/-21; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/moe_bf16.py` modified +63/-4
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +132/-54; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_qsa_gfx950.py` modified +58/-23; `test/runtime/test_qwen4_exp_monokernel_seam.py` modified +43/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_qsa_gfx950.py`, `test/runtime/test_qwen4_exp_monokernel_seam.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4147 - feat(qwen4): support NVFP4 QSA KV cache and MoE checkpoints

- Link: https://github.com/lightseekorg/tokenspeed/pull/4147
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp.py`, `test/runtime/test_qwen4_exp.py`, `test/runtime/test_qwen4_exp_fp4_kv.py`; associated commits `c9730a2092ca`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +5688/-400, 7777 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +165/-5 (170 lines); hunks: -18,19 +18,30; -107,9 +118,7 @@ def __init__(; symbols: Qwen4ExpVisionConfig, __init__, layer_types, short_conv_layer_ids, touching `Qwen4ExpVisionConfig, __init__, layer_types`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +40/-7 (47 lines); hunks: -88,6 +88,35 @@ class Qwen4ExpRecipe(QwenGDNRecipe):; -119,17 +148,21 @@ def max_padding_fraction(self) -> float:; symbols: Qwen4ExpRecipe, __init__, _validate_fp4_kv, _text_config, touching `Qwen4ExpRecipe, __init__, _validate_fp4_kv`; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +14/-1 (15 lines); hunks: -986,4 +986,17 @@ def get_model_config_for_expert_location(cls, config):; symbols: get_model_config_for_expert_location, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration, touching `get_model_config_for_expert_location, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration`; `test/runtime/test_qwen4_exp_fp4_kv.py` added +441/-0 (441 lines); hunks: -0,0 +1,441; symbols: _fp4_recipe, test_fp4_recipe_plans_payload_and_scale_fields, test_fp4_recipe_rejects_missing_qsa, test_fp4_recipe_rejects_decode_monokernel, touching `_fp4_recipe, test_fp4_recipe_plans_payload_and_scale_fields, test_fp4_recipe_rejects_missing_qsa`.
- Code diff details:
  - `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +165/-5 (170 lines); hunks: -18,19 +18,30; -107,9 +118,7 @@ def __init__(; symbols: Qwen4ExpVisionConfig, __init__, layer_types, short_conv_layer_ids
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +40/-7 (47 lines); hunks: -88,6 +88,35 @@ class Qwen4ExpRecipe(QwenGDNRecipe):; -119,17 +148,21 @@ def max_padding_fraction(self) -> float:; symbols: Qwen4ExpRecipe, __init__, _validate_fp4_kv, _text_config
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +14/-1 (15 lines); hunks: -986,4 +986,17 @@ def get_model_config_for_expert_location(cls, config):; symbols: get_model_config_for_expert_location, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration
  - `test/runtime/test_qwen4_exp_fp4_kv.py` added +441/-0 (441 lines); hunks: -0,0 +1,441; symbols: _fp4_recipe, test_fp4_recipe_plans_payload_and_scale_fields, test_fp4_recipe_rejects_missing_qsa, test_fp4_recipe_rejects_decode_monokernel
  - `test/runtime/test_qwen4_exp.py` modified +1/-1 (2 lines); hunks: -3759,7 +3759,7 @@ def test_ple_hot_cache_cli_rejects_targets_without_ple(tmp...; symbols: test_ple_hot_cache_cli_rejects_targets_without_ple
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/configs/qwen4_exp_config.py
@@ -18,19 +18,30 @@
-"""Qwen4-Exp text and multimodal configuration definitions."""
+"""Runtime configurations for Qwen4-Exp and Qwen4 MoE."""
+from transformers import PretrainedConfig
+from tokenspeed.runtime.configs.qwen3_vision_config import Qwen3VLVisionConfig
+QWEN4_MULTIMODAL_ARCHITECTURES = frozenset(
+    {"Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"}
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py
@@ -88,6 +88,35 @@ class Qwen4ExpRecipe(QwenGDNRecipe):
+    def __init__(self, **kwargs) -> None:
+        super().__init__(**kwargs)
+        if self.attn_config.kv_cache_dtype is torch.float4_e2m1fn_x2:
+            self._validate_fp4_kv()
+    def _validate_fp4_kv(self) -> None:
+        """FP4 KV reads through the QSA sparse kernel on every side that stores it."""
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -986,4 +986,17 @@ def get_model_config_for_expert_location(cls, config):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +165/-5; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/qwen4_exp.py` modified +40/-7; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +14/-1
  - tests: `test/runtime/test_qwen4_exp_fp4_kv.py` added +441/-0; `test/runtime/test_qwen4_exp.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp_fp4_kv.py`, `test/runtime/test_qwen4_exp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4193 - perf(qwen4): serve Qwen4-35B-A3B on gfx950 with existing kernels

- Link: https://github.com/lightseekorg/tokenspeed/pull/4193
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_qwen4_exp_draft_quantization.py`; associated commits `44db2f706c30`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +163/-38, 381 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_qwen4_exp_draft_quantization.py` modified +7/-2 (9 lines); hunks: -304,8 +304,13 @@ def test_draft_projects_through_the_fp8_copy_and_the_target...; symbols: test_draft_projects_through_the_fp8_copy_and_the_target_head_is_unchanged, test_draft_quantization_serves_only_qwen38_mtp_drafts, test_draft_quantization_serves_only_qwen4_exp_mtp_drafts, touching `test_draft_projects_through_the_fp8_copy_and_the_target_head_is_unchanged, test_draft_quantization_serves_only_qwen38_mtp_drafts, test_draft_quantization_serves_only_qwen4_exp_mtp_drafts`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +16/-12 (28 lines); hunks: -120,8 +120,9 @@ Qwen3.8-Flash-Next decode batches.; -3914,7 +3915,8 @@ whole row once.; `python/tokenspeed/runtime/utils/server_args.py` modified +13/-10 (23 lines); hunks: -244,10 +244,13 @@ def _checkpoint_architectures(; -5722,21 +5725,21 @@ def add_cli_args(parser: argparse.ArgumentParser):; symbols: _checkpoint_architectures, add_cli_args, touching `_checkpoint_architectures, add_cli_args`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/mm.py` modified +17/-0 (17 lines); hunks: -2043,6 +2043,23 @@ def launch_gluon_mm_a16w16_medium_gfx950(; symbols: launch_gluon_mm_a16w16_medium_gfx950, touching `launch_gluon_mm_a16w16_medium_gfx950`.
- Code diff details:
  - `test/runtime/models/test_qwen4_exp_draft_quantization.py` modified +7/-2 (9 lines); hunks: -304,8 +304,13 @@ def test_draft_projects_through_the_fp8_copy_and_the_target...; symbols: test_draft_projects_through_the_fp8_copy_and_the_target_head_is_unchanged, test_draft_quantization_serves_only_qwen38_mtp_drafts, test_draft_quantization_serves_only_qwen4_exp_mtp_drafts
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +16/-12 (28 lines); hunks: -120,8 +120,9 @@ Qwen3.8-Flash-Next decode batches.; -3914,7 +3915,8 @@ whole row once.
  - `python/tokenspeed/runtime/utils/server_args.py` modified +13/-10 (23 lines); hunks: -244,10 +244,13 @@ def _checkpoint_architectures(; -5722,21 +5725,21 @@ def add_cli_args(parser: argparse.ArgumentParser):; symbols: _checkpoint_architectures, add_cli_args
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/mm.py` modified +17/-0 (17 lines); hunks: -2043,6 +2043,23 @@ def launch_gluon_mm_a16w16_medium_gfx950(; symbols: launch_gluon_mm_a16w16_medium_gfx950
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/gemv.py` modified +12/-0 (12 lines); hunks: -133,6 +133,9; -1143,6 +1146,15 @@ def supports_gluon_gemv_a16w16_gfx950(m: int, n: int, k:...; symbols: supports_gluon_gemv_a16w16_gfx950
- Key code excerpts:

```diff
diff -- test/runtime/models/test_qwen4_exp_draft_quantization.py
@@ -304,8 +304,13 @@ def test_draft_projects_through_the_fp8_copy_and_the_target_head_is_unchanged(
-def test_draft_quantization_serves_only_qwen38_mtp_drafts():
-    for arch in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration"):
+def test_draft_quantization_serves_only_qwen4_exp_mtp_drafts():
+    for arch in (
+        "Qwen4ExpForCausalLM",
+        "Qwen4ExpForConditionalGeneration",
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md
@@ -120,8 +120,9 @@ Qwen3.8-Flash-Next decode batches.
-  model sends, in cold-cache sweeps at Kimi K3 TP8, Muse Spark TP4/TP8 and
-  Qwen3.8-Flash-Next TP1/TP2 shapes; table comments note the exceptions.
+  model sends, in cold-cache sweeps at Kimi K3 TP8, Muse Spark TP4/TP8,
+  Qwen3.8-Flash-Next TP1/TP2 and Qwen4-35B-A3B TP1 shapes; table comments
+  note the exceptions.
@@ -3914,7 +3915,8 @@ whole row once.
diff -- python/tokenspeed/runtime/utils/server_args.py
@@ -244,10 +244,13 @@ def _checkpoint_architectures(
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_qwen4_exp_draft_quantization.py` modified +7/-2
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +16/-12; `python/tokenspeed/runtime/utils/server_args.py` modified +13/-10; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/mm.py` modified +17/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/gemv.py` modified +12/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/hyperconnection.py` modified +5/-5; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/fp16/decode_gemv.py` modified +8/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_qwen4_exp_draft_quantization.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4244 - perf(kernel): fuse Qwen4-Exp gated residual mixing in prefill

- Link: https://github.com/lightseekorg/tokenspeed/pull/4244
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp.py`; associated commits `fd907c4501a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +2859/-22, 3112 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp.py` modified +26/-10 (36 lines); hunks: -47,6 +47,7; -85,6 +86,7; symbols: _init_qwen4_exp_extensions, can_combine_before_attention, _prepare_attention, _finish_attention, touching `_init_qwen4_exp_extensions, can_combine_before_attention, _prepare_attention`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +26/-10 (36 lines); hunks: -47,6 +47,7; -85,6 +86,7; symbols: _init_qwen4_exp_extensions, can_combine_before_attention, _prepare_attention, _finish_attention
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -47,6 +47,7 @@
+    prepare_gated_residual_prefill_weights,
@@ -85,6 +86,7 @@
+from tokenspeed.runtime.utils.env import global_server_args_dict
@@ -196,6 +198,10 @@ def _init_qwen4_exp_extensions(
+    def can_combine_before_attention(self) -> bool:
+        """Whether injection and the attention mixer have no intervening gather or PLE."""
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp.py` modified +26/-10
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4315 - feat(spec): support DFlash2 drafts for Qwen4-35B-A3B

- Link: https://github.com/lightseekorg/tokenspeed/pull/4315
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp.py`, `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `test/runtime/test_qwen4_exp_aux_capture.py`, `test/runtime/test_qwen4_exp_monokernel_seam.py`; associated commits `97dc011d845e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +642/-12, 850 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen4_exp.py` modified +78/-4 (82 lines); hunks: -67,6 +67,7; -268,6 +269,22 @@ def _run_mlp(self, mixed: torch.Tensor, residuals, ctx: For...; symbols: _run_mlp, _capture_attention_input, Qwen4ExpLinearDecoderLayer, forward, touching `_run_mlp, _capture_attention_input, Qwen4ExpLinearDecoderLayer`; `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +17/-0 (17 lines); hunks: -492,6 +492,7 @@ def _decode(; -501,6 +502,7 @@ def _decode(; symbols: _decode, _draft_prefix, touching `_decode, _draft_prefix`; `test/runtime/test_qwen4_exp_aux_capture.py` added +442/-0 (442 lines); hunks: -0,0 +1,442; symbols: _text_config, _model_dtype, _load_hc, _Mixer, touching `_text_config, _model_dtype, _load_hc`; `test/runtime/test_qwen4_exp_monokernel_seam.py` modified +66/-1 (67 lines); hunks: -212,15 +212,23 @@ def __init__(self) -> None:; -329,6 +337,63 @@ def test_a_launch_refuses_a_pending_residual() -> None:; symbols: __init__, forward, _MonokernelLayer, _DeltaMonokernelLayer, touching `__init__, forward, _MonokernelLayer`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +78/-4 (82 lines); hunks: -67,6 +67,7; -268,6 +269,22 @@ def _run_mlp(self, mixed: torch.Tensor, residuals, ctx: For...; symbols: _run_mlp, _capture_attention_input, Qwen4ExpLinearDecoderLayer, forward
  - `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +17/-0 (17 lines); hunks: -492,6 +492,7 @@ def _decode(; -501,6 +502,7 @@ def _decode(; symbols: _decode, _draft_prefix
  - `test/runtime/test_qwen4_exp_aux_capture.py` added +442/-0 (442 lines); hunks: -0,0 +1,442; symbols: _text_config, _model_dtype, _load_hc, _Mixer
  - `test/runtime/test_qwen4_exp_monokernel_seam.py` modified +66/-1 (67 lines); hunks: -212,15 +212,23 @@ def __init__(self) -> None:; -329,6 +337,63 @@ def test_a_launch_refuses_a_pending_residual() -> None:; symbols: __init__, forward, _MonokernelLayer, _DeltaMonokernelLayer
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp.py
@@ -67,6 +67,7 @@
+from tokenspeed.runtime.models.base.transformer_model import notify_target_capture
@@ -268,6 +269,22 @@ def _run_mlp(self, mixed: torch.Tensor, residuals, ctx: ForwardContext):
+def _capture_attention_input(
+    mixed: torch.Tensor, aux_hidden_states: list[torch.Tensor] | None
+) -> None:
+    """Append a capture layer's attention input to ``aux_hidden_states``.
diff -- python/tokenspeed/runtime/models/qwen4_exp_monokernel.py
@@ -492,6 +492,7 @@ def _decode(
+        aux_hidden_states: list[torch.Tensor] | None = None,
@@ -501,6 +502,7 @@ def _decode(
+        _refuse_aux_capture(aux_hidden_states)
@@ -619,6 +621,7 @@ def _decode(
+        aux_hidden_states: list[torch.Tensor] | None = None,
@@ -629,6 +632,7 @@ def _decode(
diff -- test/runtime/test_qwen4_exp_aux_capture.py
@@ -0,0 +1,442 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp.py` modified +78/-4; `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +17/-0
  - tests: `test/runtime/test_qwen4_exp_aux_capture.py` added +442/-0; `test/runtime/test_qwen4_exp_monokernel_seam.py` modified +66/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_qwen4_exp_aux_capture.py`, `test/runtime/test_qwen4_exp_monokernel_seam.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4221 - feat(kernel): serve Qwen4-35B-A3B in the gfx950 Qwen4-Exp decode monokernels

- Link: https://github.com/lightseekorg/tokenspeed/pull/4221
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `test/runtime/test_qwen4_exp_monokernel_prepare.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/README.md`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/dims.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/gdn.py` and 24 files; associated commits `eb0ac4dd9a77`
- Generated inventory (not a manual audit): GitHub files API, 25 files, +3837/-1336, 8725 patch lines available.

- `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` modified +8/-0 (8 lines); hunks: -302,6 +302,7 @@ def _moe_tensors(mlp) -> tuple[dict, bool]:; -597,6 +598,13 @@ def prepare_monokernel(self, final_mixer: torch.nn.Module |...; symbols: _moe_tensors, prepare_monokernel
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py` modified +737/-241 (978 lines); hunks: -18,19 +18,23; -50,13 +54,35; symbols: _cases, _bf16_weight, _same, _Mixer
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/qsa.py` modified +347/-227 (574 lines); hunks: -28,13 +28,18; -47,22 +52,25; symbols: regions, prologue_tasks, score_groups, stages
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/moe.py` modified +358/-136 (494 lines); hunks: -20,32 +20,39; -64,24 +71,33; symbols: regions, expert_parts, shared_blocks, up_tasks
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/dims.py` modified +409/-4 (413 lines); hunks: -18,15 +18,420; symbols: _pow2, Dims, width, groups
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_qsa_gfx950.py` modified +281/-73 (354 lines); hunks: -18,28 +18,32; -57,13 +61,23; symbols: _score_pages, _select, _qsa_kernel, test_qsa_stages_match_tokenspeed_math
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` modified +202/-87 (289 lines); hunks: -18,20 +18,22; -58,6 +60,7; symbols: _mix_base, _up_base, _tail, _regions
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/hc.py` modified +135/-90 (225 lines); hunks: -34,23 +34,30; -70,40 +77,29; symbols: regions, stages

```diff
diff -- python/tokenspeed/runtime/models/qwen4_exp_monokernel.py
@@ -302,6 +302,7 @@ def _moe_tensors(mlp) -> tuple[dict, bool]:
+        "top_k": mlp.topk.topk_config.top_k,
@@ -597,6 +598,13 @@ def prepare_monokernel(self, final_mixer: torch.nn.Module | None) -> None:
+            # The indexer's selection: blocks of compress_ratio tokens, the
+            # top block_topk of them.
+            "index_compress": indexer.compress_ratio,
+            "index_topk_blocks": indexer.block_topk,
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_qwen4_exp_layer_gfx950.py
@@ -18,19 +18,23 @@
-"""A whole Qwen3.8-Flash-Next Gated DeltaNet layer as one monokernel launch."""
+"""Whole Qwen4-Exp layers as one monokernel launch each, at the
+Qwen3.8-Flash-Next and Qwen4-35B-A3B dimensions."""
+import dataclasses
+import utils
+import qwen4_exp_reference as qref  # noqa: E402
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/qsa.py
@@ -28,13 +28,18 @@
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
