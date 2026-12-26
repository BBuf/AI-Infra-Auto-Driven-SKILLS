# TokenSpeed Reflection Beam Model PR Optimization History

## Reviewed projection change, 2026-12-07

Beam's unquantized attention projected Q/K/V and the output gate from the same input with two BF16 GEMMs. At small decode sizes both could split K and launch a reduction. [TokenSpeed #3158](https://github.com/lightseekorg/tokenspeed/pull/3158) combines the projections. Merged 2026-11-08 01:09 UTC, two files, +57/−3. Reviewed the full 126-line diff covering `python/tokenspeed/runtime/models/beam.py` and `test/runtime/models/test_beam_numerics.py`.

On NVIDIA, `BeamAttention.process_weights_after_loading` concatenates the output rows of the two weights once. Both original parameters become views of that allocation, so subsequent weight updates reach the fused path. The gate requires contiguous, unquantized BF16 weights of the expected width, no bias and no batch-invariant linear method. The AMD path keeps its platform-specific dispatch. At runtime the shared GEMM produces both outputs:

```python
out = kernel_mm(hidden_states, self.qkv_gate_bf16)
qkv, gate = out.split([self.q_size + 2 * self.kv_size, self.q_size], -1)
```

The upstream CUDA test compares both outputs with the original modules, checks the two storage pointers and zeros the gate weight to verify that an update reaches the fused output. A serving comparison also needs the actual weight dtype, local Q/K/V widths, row count and launch sequence. [Pinned caller and loader](https://github.com/lightseekorg/tokenspeed/blob/43493ad44cd7ae7246d04e2bff9548f9c23250df/python/tokenspeed/runtime/models/beam.py)

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/recipes/beam.md` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#2433](https://github.com/lightseekorg/tokenspeed/pull/2433), [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278), [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298), [#4829](https://github.com/lightseekorg/tokenspeed/pull/4829), [#4841](https://github.com/lightseekorg/tokenspeed/pull/4841), [#4846](https://github.com/lightseekorg/tokenspeed/pull/4846), [#4847](https://github.com/lightseekorg/tokenspeed/pull/4847), [#4871](https://github.com/lightseekorg/tokenspeed/pull/4871) |
| `python/tokenspeed/runtime/configs/beam_config.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#4450](https://github.com/lightseekorg/tokenspeed/pull/4450) |
| `python/tokenspeed/runtime/models/beam.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#2446](https://github.com/lightseekorg/tokenspeed/pull/2446), [#2470](https://github.com/lightseekorg/tokenspeed/pull/2470), [#2543](https://github.com/lightseekorg/tokenspeed/pull/2543), [#2581](https://github.com/lightseekorg/tokenspeed/pull/2581), [#2840](https://github.com/lightseekorg/tokenspeed/pull/2840), [#2958](https://github.com/lightseekorg/tokenspeed/pull/2958), [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986), [#3022](https://github.com/lightseekorg/tokenspeed/pull/3022), [#3098](https://github.com/lightseekorg/tokenspeed/pull/3098), [#3151](https://github.com/lightseekorg/tokenspeed/pull/3151), [#3158](https://github.com/lightseekorg/tokenspeed/pull/3158), ... (24 total) |
| `python/tokenspeed/runtime/models/beam_dflash2.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418) |
| `python/tokenspeed/runtime/models/beam_quant.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#2446](https://github.com/lightseekorg/tokenspeed/pull/2446) |
| `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#2446](https://github.com/lightseekorg/tokenspeed/pull/2446), [#2543](https://github.com/lightseekorg/tokenspeed/pull/2543), [#3466](https://github.com/lightseekorg/tokenspeed/pull/3466) |
| `test/runtime/models/beam_fixture.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418) |
| `test/runtime/models/test_beam_amd_fp8.py` | [#2446](https://github.com/lightseekorg/tokenspeed/pull/2446), [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) |
| `test/runtime/models/test_beam_constrained_decoding_launch.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418) |
| `test/runtime/models/test_beam_hopper_fp8.py` | [#2581](https://github.com/lightseekorg/tokenspeed/pull/2581) |
| `test/runtime/models/test_beam_launch.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#2544](https://github.com/lightseekorg/tokenspeed/pull/2544) |
| `test/runtime/models/test_beam_moe_quant.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#2446](https://github.com/lightseekorg/tokenspeed/pull/2446), [#2543](https://github.com/lightseekorg/tokenspeed/pull/2543), [#3894](https://github.com/lightseekorg/tokenspeed/pull/3894) |
| `test/runtime/models/test_beam_mxfp4.py` | [#2446](https://github.com/lightseekorg/tokenspeed/pull/2446) |
| `test/runtime/models/test_beam_numerics.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#2470](https://github.com/lightseekorg/tokenspeed/pull/2470), [#3158](https://github.com/lightseekorg/tokenspeed/pull/3158), [#3228](https://github.com/lightseekorg/tokenspeed/pull/3228), [#3486](https://github.com/lightseekorg/tokenspeed/pull/3486) |
| `test/runtime/test_beam_triton_attention.py` | [#2446](https://github.com/lightseekorg/tokenspeed/pull/2446) |
| `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#2470](https://github.com/lightseekorg/tokenspeed/pull/2470), [#3486](https://github.com/lightseekorg/tokenspeed/pull/3486) |
| `tokenspeed-kernel/test/nvidia/ops/test_beam_route_pdl.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418) |
| `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418), [#2446](https://github.com/lightseekorg/tokenspeed/pull/2446), [#2470](https://github.com/lightseekorg/tokenspeed/pull/2470), [#3146](https://github.com/lightseekorg/tokenspeed/pull/3146), [#3486](https://github.com/lightseekorg/tokenspeed/pull/3486) |
| `tokenspeed-kernel/test/ops/moe/test_beam_route.py` | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418) |

## PR Coverage Summary

- Git timeline checked through [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc) on 2026-12-26
- Git-traced PRs: 36
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 36
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-16 | [#2418](https://github.com/lightseekorg/tokenspeed/pull/2418) | merged | feat(beam): add day-0 Reflection's Beam support | `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_moe_quant.py`, `test/runtime/models/test_beam_launch.py` |
| 2026-10-16 | [#2433](https://github.com/lightseekorg/tokenspeed/pull/2433) | merged | docs(beam): fold the Beam recipe into models.md | `docs/recipes/beam.md` |
| 2026-10-20 | [#2446](https://github.com/lightseekorg/tokenspeed/pull/2446) | merged | feat(beam): add AMD BF16 and FP8 support | `test/runtime/models/test_beam_amd_fp8.py`, `test/runtime/models/test_beam_mxfp4.py`, `python/tokenspeed/runtime/models/beam.py` |
| 2026-10-22 | [#2544](https://github.com/lightseekorg/tokenspeed/pull/2544) | merged | docs(beam): point the recipe at the pinned gateway and test the released drafter config | `test/runtime/models/test_beam_launch.py` |
| 2026-10-23 | [#2543](https://github.com/lightseekorg/tokenspeed/pull/2543) | merged | perf(beam): write FP8 activations from the sandwich all-reduce | `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_moe_quant.py`, `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` |
| 2026-10-31 | [#2840](https://github.com/lightseekorg/tokenspeed/pull/2840) | merged | fix(spec): refuse EAGLE3/DFLASH on targets that return no aux taps | `python/tokenspeed/runtime/models/beam.py` |
| 2026-11-02 | [#2470](https://github.com/lightseekorg/tokenspeed/pull/2470) | merged | perf(beam): run Beam's fused kernels and BF16x3 router on SM90 | `test/runtime/models/test_beam_numerics.py`, `python/tokenspeed/runtime/models/beam.py`, `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py` |
| 2026-11-03 | [#2581](https://github.com/lightseekorg/tokenspeed/pull/2581) | merged | feat(beam): serve the FP8 checkpoint on SM90 | `test/runtime/models/test_beam_hopper_fp8.py`, `python/tokenspeed/runtime/models/beam.py` |
| 2026-11-03 | [#2958](https://github.com/lightseekorg/tokenspeed/pull/2958) | merged | refactor(models): share one gated MLP with per-model fused kernels | `python/tokenspeed/runtime/models/beam.py` |
| 2026-11-04 | [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986) | merged | refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP | `python/tokenspeed/runtime/models/beam.py` |
| 2026-11-05 | [#3022](https://github.com/lightseekorg/tokenspeed/pull/3022) | merged | refactor(models): run MiniMax-M3's final norm on CommManager | `python/tokenspeed/runtime/models/beam.py` |
| 2026-11-07 | [#3146](https://github.com/lightseekorg/tokenspeed/pull/3146) | merged | perf(beam): run the fused SSMax Q/K norm at TP2 and TP4 | `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/qk_rmsnorm_ssmax.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/README.md` |
| 2026-11-07 | [#3151](https://github.com/lightseekorg/tokenspeed/pull/3151) | merged | perf(kernel): prefer the BF16x3 FP32 GEMM for split weights | `python/tokenspeed/runtime/models/beam.py` |
| 2026-11-08 | [#3158](https://github.com/lightseekorg/tokenspeed/pull/3158) | merged | perf(beam): run the BF16 Q/K/V and output gate projections as one GEMM | `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_numerics.py` |
| 2026-11-09 | [#3228](https://github.com/lightseekorg/tokenspeed/pull/3228) | merged | feat(sampling): sample vocab-sharded logits with sonic under TP | `test/runtime/models/test_beam_numerics.py`, `python/tokenspeed/runtime/models/beam.py` |
| 2026-11-10 | [#3098](https://github.com/lightseekorg/tokenspeed/pull/3098) | merged | feat(lm-head): support tensor parallel heads across attention DP groups | `python/tokenspeed/runtime/models/beam.py` |
| 2026-11-16 | [#3466](https://github.com/lightseekorg/tokenspeed/pull/3466) | merged | perf(beam): fuse prefill sandwich boundaries in workspace-sized row slices | `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` |
| 2026-11-16 | [#3486](https://github.com/lightseekorg/tokenspeed/pull/3486) | merged | docs: require kernels to generalize beyond example configurations | `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_numerics.py`, `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py` |
| 2026-12-04 | [#4162](https://github.com/lightseekorg/tokenspeed/pull/4162) | merged | fix(comm): fuse the layer-boundary all-reduce by the producer's layout | `python/tokenspeed/runtime/models/beam.py` |
| 2026-12-04 | [#4158](https://github.com/lightseekorg/tokenspeed/pull/4158) | merged | feat(moe): fuse the router and the shared expert into MoEBlock | `python/tokenspeed/runtime/models/beam.py` |
| 2026-12-06 | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278) | merged | docs: refactor user guides and navigation | `docs/recipes/beam.md` |
| 2026-12-07 | [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) | merged | docs: select hardware in each model recipe to generate its launch command | `docs/recipes/beam.md` |
| 2026-12-09 | [#3894](https://github.com/lightseekorg/tokenspeed/pull/3894) | merged | perf(dsv41,moe): add gated BF16 MegaGate routing, MegaMHC staging, and Triton expert load recording | `test/runtime/models/test_beam_moe_quant.py`, `python/tokenspeed/runtime/models/beam.py` |
| 2026-12-12 | [#4450](https://github.com/lightseekorg/tokenspeed/pull/4450) | merged | feat(model): serve Amazon Ergo MXFP4, BF16, and DSpark | `python/tokenspeed/runtime/configs/beam_config.py` |
| 2026-12-14 | [#4601](https://github.com/lightseekorg/tokenspeed/pull/4601) | merged | refactor(models): run the Qwen3.5 and Qwen3-Omni backbones on the base loop | `python/tokenspeed/runtime/models/beam.py` |
| 2026-12-15 | [#4676](https://github.com/lightseekorg/tokenspeed/pull/4676) | merged | perf(dsv41): overlap the MoE shared expert with routing under HIP graphs | `python/tokenspeed/runtime/models/beam.py` |
| 2026-12-15 | [#4706](https://github.com/lightseekorg/tokenspeed/pull/4706) | merged | Revert "perf(dsv41): overlap the MoE shared expert with routing under HIP graphs" | `python/tokenspeed/runtime/models/beam.py` |
| 2026-12-17 | [#4805](https://github.com/lightseekorg/tokenspeed/pull/4805) | merged | fix(lm-head): gather a head sharded over attention TP under attention DP | `python/tokenspeed/runtime/models/beam.py` |
| 2026-12-18 | [#4829](https://github.com/lightseekorg/tokenspeed/pull/4829) | merged | docs(recipes): state shared builder and MI355X guidance once | `docs/recipes/beam.md` |
| 2026-12-18 | [#4841](https://github.com/lightseekorg/tokenspeed/pull/4841) | merged | docs(recipes): tell GB200 trays from B200 nodes in the builder | `docs/recipes/beam.md` |
| 2026-12-18 | [#4846](https://github.com/lightseekorg/tokenspeed/pull/4846) | merged | docs(recipes): restructure the model recipes and state shared guidance once | `docs/recipes/beam.md` |
| 2026-12-18 | [#4847](https://github.com/lightseekorg/tokenspeed/pull/4847) | merged | docs(recipes): use Hub model IDs instead of placeholder paths | `docs/recipes/beam.md` |
| 2026-12-18 | [#4871](https://github.com/lightseekorg/tokenspeed/pull/4871) | merged | docs: align page titles and headings | `docs/recipes/beam.md` |
| 2026-12-23 | [#4444](https://github.com/lightseekorg/tokenspeed/pull/4444) | merged | refactor(models): share EAGLE3/DFLASH aux capture through a mixin with clearer capture-id errors | `python/tokenspeed/runtime/models/beam.py` |
| 2026-12-24 | [#5107](https://github.com/lightseekorg/tokenspeed/pull/5107) | merged | perf(dspark): greedy point proposals and a vocab-shard Markov walk | `python/tokenspeed/runtime/models/beam.py` |
| 2026-12-25 | [#5090](https://github.com/lightseekorg/tokenspeed/pull/5090) | merged | feat(glm-5.4): add glm5.4 serving support for blackwell and cdna4 | `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_amd_fp8.py` |

## Per-PR Diff Audit Cards

### PR #2418 - feat(beam): add day-0 Reflection's Beam support

- Link: https://github.com/lightseekorg/tokenspeed/pull/2418
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/beam.md`, `python/tokenspeed/runtime/configs/beam_config.py`, `python/tokenspeed/runtime/models/beam.py`, `python/tokenspeed/runtime/models/beam_dflash2.py`, `python/tokenspeed/runtime/models/beam_quant.py` and 15 files; associated commits `6f834a96e078`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +12248/-268, 13464 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` added +1679/-0 (1679 lines); hunks: -0,0 +1,1679; symbols: beam_kernels, scale_pair_rejection, _round_residual_admits, depth_scale_coefficients, touching `beam_kernels, scale_pair_rejection, _round_residual_admits`; `test/runtime/models/test_beam_moe_quant.py` added +937/-0 (937 lines); hunks: -0,0 +1,937; symbols: each, _moe, _model, _config, touching `each, _moe, _model`; `test/runtime/models/test_beam_launch.py` added +844/-0 (844 lines); hunks: -0,0 +1,844; symbols: platform, test_the_config_round_trips, test_the_config_refuses_what_beam_does_not_serve, test_an_override_cannot_set_a_field_beam_fixes, touching `platform, test_the_config_round_trips, test_the_config_refuses_what_beam_does_not_serve`; `test/runtime/models/test_beam_numerics.py` added +430/-0 (430 lines); hunks: -0,0 +1,430; symbols: _norm, cpu_rmsnorm, _tiny_model, _bf16, touching `_norm, cpu_rmsnorm, _tiny_model`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` added +1679/-0 (1679 lines); hunks: -0,0 +1,1679; symbols: beam_kernels, scale_pair_rejection, _round_residual_admits, depth_scale_coefficients
  - `test/runtime/models/test_beam_moe_quant.py` added +937/-0 (937 lines); hunks: -0,0 +1,937; symbols: each, _moe, _model, _config
  - `test/runtime/models/test_beam_launch.py` added +844/-0 (844 lines); hunks: -0,0 +1,844; symbols: platform, test_the_config_round_trips, test_the_config_refuses_what_beam_does_not_serve, test_an_override_cannot_set_a_field_beam_fixes
  - `test/runtime/models/test_beam_numerics.py` added +430/-0 (430 lines); hunks: -0,0 +1,430; symbols: _norm, cpu_rmsnorm, _tiny_model, _bf16
  - `python/tokenspeed/runtime/models/beam_quant.py` added +351/-0 (351 lines); hunks: -0,0 +1,351; symbols: _ct_args_refusal, _ct_fp8_dynamic_refusal, beam_checkpoint_format, _round_to_bf16
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -0,0 +1,1679 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_beam_moe_quant.py
@@ -0,0 +1,937 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_beam_launch.py
@@ -0,0 +1,844 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` added +1679/-0; `python/tokenspeed/runtime/models/beam_quant.py` added +351/-0; `python/tokenspeed/runtime/configs/beam_config.py` added +348/-0; `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` added +248/-0
  - tests: `test/runtime/models/test_beam_moe_quant.py` added +937/-0; `test/runtime/models/test_beam_launch.py` added +844/-0; `test/runtime/models/test_beam_numerics.py` added +430/-0; `test/runtime/models/beam_fixture.py` added +156/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_moe_quant.py`, `test/runtime/models/test_beam_launch.py`, `test/runtime/models/test_beam_numerics.py`, `test/runtime/models/beam_fixture.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2433 - docs(beam): fold the Beam recipe into models.md

- Link: https://github.com/lightseekorg/tokenspeed/pull/2433
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/beam.md`; associated commits `2381a2958316`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +30/-743, 788 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/recipes/beam.md` removed +0/-734 (734 lines); hunks: -1,734 +0,0; symbols: and, touching `and`.
- Code diff details:
  - `docs/recipes/beam.md` removed +0/-734 (734 lines); hunks: -1,734 +0,0; symbols: and
- Key code excerpts:

```diff
diff -- docs/recipes/beam.md
@@ -1,734 +0,0 @@
-# Beam
-## What must change together
-| Boundary | Beam contract |
-| --- | --- |
-| Config/entry | `model_type=beam`, `BeamForCausalLM`, per-layer-type RoPE and `mlp_layer_types` |
-| RMSNorm | Normalize and multiply affine weights in FP32, then cast to activation dtype |
```

- Extracted files (not manually reviewed):
  - docs: `docs/recipes/beam.md` removed +0/-734
- Risk and verification: The matched documentation or recipe is in `docs/recipes/beam.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #2446 - feat(beam): add AMD BF16 and FP8 support

- Link: https://github.com/lightseekorg/tokenspeed/pull/2446
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`, `python/tokenspeed/runtime/models/beam_quant.py`, `python/tokenspeed/runtime/models/beam_sandwich_fusion.py`, `test/runtime/models/test_beam_amd_fp8.py`, `test/runtime/models/test_beam_moe_quant.py` and 8 files; associated commits `dc82e0753632`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 63 files, +7140/-142, 8552 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_beam_amd_fp8.py` added +536/-0 (536 lines); hunks: -0,0 +1,536; symbols: test_beam_scheduler_preserves_nonmixed_capacity_and_explicit_opt_in, amd_platform, _fp8_layer, test_amd_default_formats_select_registry_backend_and_scale_routes_once, touching `test_beam_scheduler_preserves_nonmixed_capacity_and_explicit_opt_in, amd_platform, _fp8_layer`; `test/runtime/models/test_beam_mxfp4.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: mxfp4_config, test_bf16_precision_policy_keeps_input_and_backend_validation, test_beam_mxfp4_keeps_packed_experts_and_bf16_dense_weights, test_beam_mxfp4_refuses_invalid_checkpoint_tensors, touching `mxfp4_config, test_bf16_precision_policy_keeps_input_and_backend_validation, test_beam_mxfp4_keeps_packed_experts_and_bf16_dense_weights`; `python/tokenspeed/runtime/models/beam.py` modified +72/-11 (83 lines); hunks: -302,6 +302,22 @@ def _forward_token_fp8(; -899,6 +915,11 @@ class BeamVendorMoE(BeamMoE):; symbols: _forward_token_fp8, forward_unfused, BeamResidualFoldRMSNorm, BeamVendorMoE, touching `_forward_token_fp8, forward_unfused, BeamResidualFoldRMSNorm`; `test/runtime/models/test_beam_moe_quant.py` modified +76/-0 (76 lines); hunks: -30,6 +30,7; -40,6 +41,7; symbols: nvidia_platform, _moe, test_quantized_experts_need_the_vendor_moe, test_nvidia_mxfp4_experts_remain_unsupported, touching `nvidia_platform, _moe, test_quantized_experts_need_the_vendor_moe`.
- Code diff details:
  - `test/runtime/models/test_beam_amd_fp8.py` added +536/-0 (536 lines); hunks: -0,0 +1,536; symbols: test_beam_scheduler_preserves_nonmixed_capacity_and_explicit_opt_in, amd_platform, _fp8_layer, test_amd_default_formats_select_registry_backend_and_scale_routes_once
  - `test/runtime/models/test_beam_mxfp4.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: mxfp4_config, test_bf16_precision_policy_keeps_input_and_backend_validation, test_beam_mxfp4_keeps_packed_experts_and_bf16_dense_weights, test_beam_mxfp4_refuses_invalid_checkpoint_tensors
  - `python/tokenspeed/runtime/models/beam.py` modified +72/-11 (83 lines); hunks: -302,6 +302,22 @@ def _forward_token_fp8(; -899,6 +915,11 @@ class BeamVendorMoE(BeamMoE):; symbols: _forward_token_fp8, forward_unfused, BeamResidualFoldRMSNorm, BeamVendorMoE
  - `test/runtime/models/test_beam_moe_quant.py` modified +76/-0 (76 lines); hunks: -30,6 +30,7; -40,6 +41,7; symbols: nvidia_platform, _moe, test_quantized_experts_need_the_vendor_moe, test_nvidia_mxfp4_experts_remain_unsupported
  - `python/tokenspeed/runtime/models/beam_quant.py` modified +59/-8 (67 lines); hunks: -18,7 +18,7; -30,6 +30,9; symbols: _ct_fp8_dynamic_refusal, beam_checkpoint_format, _module_role, _check_mxfp4
- Key code excerpts:

```diff
diff -- test/runtime/models/test_beam_amd_fp8.py
@@ -0,0 +1,536 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_beam_mxfp4.py
@@ -0,0 +1,195 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/beam.py
@@ -302,6 +302,22 @@ def _forward_token_fp8(
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_beam_amd_fp8.py` added +536/-0; `test/runtime/models/test_beam_mxfp4.py` added +195/-0; `test/runtime/models/test_beam_moe_quant.py` modified +76/-0; `test/runtime/test_beam_triton_attention.py` added +484/-0; `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +41/-3
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +72/-11; `python/tokenspeed/runtime/models/beam_quant.py` modified +59/-8; `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_amd_fp8.py`, `test/runtime/models/test_beam_mxfp4.py`, `test/runtime/models/test_beam_moe_quant.py`, `test/runtime/test_beam_triton_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2544 - docs(beam): point the recipe at the pinned gateway and test the released drafter config

- Link: https://github.com/lightseekorg/tokenspeed/pull/2544
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_beam_launch.py`; associated commits `45ca37927d53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +47/-24, 146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_beam_launch.py` modified +44/-22 (66 lines); hunks: -664,8 +664,8 @@ def test_the_registered_tokenizer_loads_local_canonical_meta...; -674,7 +674,7 @@ def _drafter_config():; symbols: test_the_registered_tokenizer_loads_local_canonical_metadata, _drafter_config, touching `test_the_registered_tokenizer_loads_local_canonical_metadata, _drafter_config`.
- Code diff details:
  - `test/runtime/models/test_beam_launch.py` modified +44/-22 (66 lines); hunks: -664,8 +664,8 @@ def test_the_registered_tokenizer_loads_local_canonical_meta...; -674,7 +674,7 @@ def _drafter_config():; symbols: test_the_registered_tokenizer_loads_local_canonical_metadata, _drafter_config
- Key code excerpts:

```diff
diff -- test/runtime/models/test_beam_launch.py
@@ -664,8 +664,8 @@ def test_the_registered_tokenizer_loads_local_canonical_metadata(tmp_path):
-def _drafter_config():
-    """Beam's drafter config (RoPE, window, block) on one small layer."""
+def _drafter_config(max_position_embeddings):
+    """Drafter config (RoPE, window, block) on one small layer."""
@@ -674,7 +674,7 @@ def _drafter_config():
-        max_position_embeddings=262144,
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_beam_launch.py` modified +44/-22
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_launch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2543 - perf(beam): write FP8 activations from the sandwich all-reduce

- Link: https://github.com/lightseekorg/tokenspeed/pull/2543
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`, `python/tokenspeed/runtime/models/beam_sandwich_fusion.py`, `test/runtime/models/test_beam_moe_quant.py`; associated commits `fe3ef1dd7d60`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +905/-85, 1581 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +54/-24 (78 lines); hunks: -204,11 +204,10 @@ class BeamRMSNorm(RMSNorm):; -218,6 +217,7 @@ class BeamRMSNorm(RMSNorm):; symbols: BeamRMSNorm, __init__, forward, touching `BeamRMSNorm, __init__, forward`; `test/runtime/models/test_beam_moe_quant.py` modified +75/-0 (75 lines); hunks: -678,6 +678,81 @@ def test_the_offered_token_fp8_is_consumed_once(server, mon...; symbols: test_the_offered_token_fp8_is_consumed_once, test_norm_fp8_offer_matches_separate_quantization, equal_outputs, test_dense_fp8_offer_is_owned_by_one_call, touching `test_the_offered_token_fp8_is_consumed_once, test_norm_fp8_offer_matches_separate_quantization, equal_outputs`; `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` modified +17/-1 (18 lines); hunks: -51,6 +51,7; -178,7 +179,18 @@ def _boundary(norm, x, residual, out, x_scale, residual_sca...; symbols: _boundary, BeamSandwichNorm, touching `_boundary, BeamSandwichNorm`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +54/-24 (78 lines); hunks: -204,11 +204,10 @@ class BeamRMSNorm(RMSNorm):; -218,6 +217,7 @@ class BeamRMSNorm(RMSNorm):; symbols: BeamRMSNorm, __init__, forward
  - `test/runtime/models/test_beam_moe_quant.py` modified +75/-0 (75 lines); hunks: -678,6 +678,81 @@ def test_the_offered_token_fp8_is_consumed_once(server, mon...; symbols: test_the_offered_token_fp8_is_consumed_once, test_norm_fp8_offer_matches_separate_quantization, equal_outputs, test_dense_fp8_offer_is_owned_by_one_call
  - `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` modified +17/-1 (18 lines); hunks: -51,6 +51,7; -178,7 +179,18 @@ def _boundary(norm, x, residual, out, x_scale, residual_sca...; symbols: _boundary, BeamSandwichNorm
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -204,11 +204,10 @@ class BeamRMSNorm(RMSNorm):
-    FP8 GEMM (``BeamDecoderLayer`` sets ``_token_fp8_consumer``) normalizes
-    that attention's decode rows with ``rmsnorm_quantize_fp8``
-    (``quantization.rmsnorm_fp8``), whose launch also writes them quantized per
-    token, and offers the codes to the attention, which then skips its own
-    quantization of the rows.
+    FP8 GEMM, or a post-attention norm whose dense MLP runs gate/up as an FP8
diff -- test/runtime/models/test_beam_moe_quant.py
@@ -678,6 +678,81 @@ def test_the_offered_token_fp8_is_consumed_once(server, monkeypatch):
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 kernels need CUDA")
+@pytest.mark.parametrize("sandwich", [False, True])
+@pytest.mark.parametrize("consumer_kind", ["dense", "attention"])
+def test_norm_fp8_offer_matches_separate_quantization(server, sandwich, consumer_kind):
+    """Real norm and GEMM kernels agree with separately quantizing the BF16 rows."""
+    from tokenspeed.runtime.models.beam_sandwich_fusion import BeamSandwichNorm
diff -- python/tokenspeed/runtime/models/beam_sandwich_fusion.py
@@ -51,6 +51,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +54/-24; `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` modified +17/-1
  - tests: `test/runtime/models/test_beam_moe_quant.py` modified +75/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_moe_quant.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2840 - fix(spec): refuse EAGLE3/DFLASH on targets that return no aux taps

- Link: https://github.com/lightseekorg/tokenspeed/pull/2840
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `e815bc88f48b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +122/-8, 364 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +1/-0 (1 lines); hunks: -1520,6 +1520,7 @@ def __call__(; symbols: __call__, BeamForCausalLM, __init__, touching `__call__, BeamForCausalLM, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +1/-0 (1 lines); hunks: -1520,6 +1520,7 @@ def __call__(; symbols: __call__, BeamForCausalLM, __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1520,6 +1520,7 @@ def __call__(
+    supports_aux_capture = True
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2470 - perf(beam): run Beam's fused kernels and BF16x3 router on SM90

- Link: https://github.com/lightseekorg/tokenspeed/pull/2470
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_numerics.py`, `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py`, `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py`; associated commits `b35bb12b45b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +85/-49, 372 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_beam_numerics.py` modified +26/-1 (27 lines); hunks: -28,6 +28,7; -36,6 +37,7; symbols: test_the_route_weights_are_fp32_and_take_the_routed_scale_once, test_beams_kernels_serve_nvidia_sm90_to_sm103, test_the_loader_maps_beams_norm_names_and_checks_the_checkpoint, test_logits_projection_and_softcap_dtypes, touching `test_the_route_weights_are_fp32_and_take_the_routed_scale_once, test_beams_kernels_serve_nvidia_sm90_to_sm103, test_the_loader_maps_beams_norm_names_and_checks_the_checkpoint`; `python/tokenspeed/runtime/models/beam.py` modified +9/-7 (16 lines); hunks: -59,10 +59,9; -133,10 +132,13; symbols: beam_kernels, __init__, process_weights_after_loading, touching `beam_kernels, __init__, process_weights_after_loading`; `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py` modified +6/-6 (12 lines); hunks: -61,13 +61,13; -450,7 +450,7 @@ def _qk(name: str | None, inputs) -> tuple[torch.Tensor, tor...; symbols: _qk, test_qk_triton_equals_torch_byte_for_byte, test_qk_graph_replay_follows_live_inputs, touching `_qk, test_qk_triton_equals_torch_byte_for_byte, test_qk_graph_replay_follows_live_inputs`; `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +3/-3 (6 lines); hunks: -21,7 +21,7; -74,12 +74,12 @@ def _on_cuda(arguments: tuple) -> tuple:; symbols: _on_cuda, platforms, touching `_on_cuda, platforms`.
- Code diff details:
  - `test/runtime/models/test_beam_numerics.py` modified +26/-1 (27 lines); hunks: -28,6 +28,7; -36,6 +37,7; symbols: test_the_route_weights_are_fp32_and_take_the_routed_scale_once, test_beams_kernels_serve_nvidia_sm90_to_sm103, test_the_loader_maps_beams_norm_names_and_checks_the_checkpoint, test_logits_projection_and_softcap_dtypes
  - `python/tokenspeed/runtime/models/beam.py` modified +9/-7 (16 lines); hunks: -59,10 +59,9; -133,10 +132,13; symbols: beam_kernels, __init__, process_weights_after_loading
  - `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py` modified +6/-6 (12 lines); hunks: -61,13 +61,13; -450,7 +450,7 @@ def _qk(name: str | None, inputs) -> tuple[torch.Tensor, tor...; symbols: _qk, test_qk_triton_equals_torch_byte_for_byte, test_qk_graph_replay_follows_live_inputs
  - `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +3/-3 (6 lines); hunks: -21,7 +21,7; -74,12 +74,12 @@ def _on_cuda(arguments: tuple) -> tuple:; symbols: _on_cuda, platforms
- Key code excerpts:

```diff
diff -- test/runtime/models/test_beam_numerics.py
@@ -28,6 +28,7 @@
+import dataclasses
@@ -36,6 +37,7 @@
+from tokenspeed_kernel.platform import ArchVersion, Platform, current_platform
@@ -226,6 +228,29 @@ def test_the_route_weights_are_fp32_and_take_the_routed_scale_once():
+def test_beams_kernels_serve_nvidia_sm90_to_sm103():
+    """Beam calls its Triton kernels on the NVIDIA architectures their CUDA tests
diff -- python/tokenspeed/runtime/models/beam.py
@@ -59,10 +59,9 @@
-from tokenspeed_kernel.platform import current_platform, pdl_enabled
+from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled
-from tokenspeed.runtime.configs.model_config import beam_default_platform
@@ -133,10 +132,13 @@
-    """Whether Beam's Triton kernels serve its calls: NVIDIA SM100 to SM103, where
-    each was checked byte for byte against the Torch statements it replaces
diff -- tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py
@@ -61,13 +61,13 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_beam_numerics.py` modified +26/-1; `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py` modified +6/-6; `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +3/-3
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +9/-7
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_numerics.py`, `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py`, `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2581 - feat(beam): serve the FP8 checkpoint on SM90

- Link: https://github.com/lightseekorg/tokenspeed/pull/2581
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_hopper_fp8.py`; associated commits `985e4ac3bbb0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +211/-10, 283 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_beam_hopper_fp8.py` added +185/-0 (185 lines); hunks: -0,0 +1,185; symbols: hopper_platform, _beam_geometry, test_hopper_fp8_experts_plan_the_triton_fp8_channel_moe, test_hopper_fp8_route_applies_the_scale_once, touching `hopper_platform, _beam_geometry, test_hopper_fp8_experts_plan_the_triton_fp8_channel_moe`; `python/tokenspeed/runtime/models/beam.py` modified +22/-10 (32 lines); hunks: -923,6 +923,8 @@ class BeamVendorMoE(BeamMoE):; -938,10 +940,18 @@ def __init__(; symbols: BeamVendorMoE, __init__, beam_moe_class, touching `BeamVendorMoE, __init__, beam_moe_class`.
- Code diff details:
  - `test/runtime/models/test_beam_hopper_fp8.py` added +185/-0 (185 lines); hunks: -0,0 +1,185; symbols: hopper_platform, _beam_geometry, test_hopper_fp8_experts_plan_the_triton_fp8_channel_moe, test_hopper_fp8_route_applies_the_scale_once
  - `python/tokenspeed/runtime/models/beam.py` modified +22/-10 (32 lines); hunks: -923,6 +923,8 @@ class BeamVendorMoE(BeamMoE):; -938,10 +940,18 @@ def __init__(; symbols: BeamVendorMoE, __init__, beam_moe_class
- Key code excerpts:

```diff
diff -- test/runtime/models/test_beam_hopper_fp8.py
@@ -0,0 +1,185 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/beam.py
@@ -923,6 +923,8 @@ class BeamVendorMoE(BeamMoE):
+    NVIDIA SM90 has no vendor kernel for these experts; its FP8 per-channel
+    experts take the same default-policy path (the Triton FP8 per-channel MoE).
@@ -938,10 +940,18 @@ def __init__(
-        amd_default = platform.is_cdna4
-        if amd_default:
+        if platform.is_hopper and fmt in (None, "nvfp4"):
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_beam_hopper_fp8.py` added +185/-0
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +22/-10
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_hopper_fp8.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2958 - refactor(models): share one gated MLP with per-model fused kernels

- Link: https://github.com/lightseekorg/tokenspeed/pull/2958
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `58ed1bcc0f6e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +430/-406, 1242 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +10/-6 (16 lines); hunks: -77,6 +77,7; -110,7 +111,6; symbols: beam_moe_agreement, BeamMLP, __init__, touching `beam_moe_agreement, BeamMLP, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +10/-6 (16 lines); hunks: -77,6 +77,7; -110,7 +111,6; symbols: beam_moe_agreement, BeamMLP, __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -77,6 +77,7 @@
+from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
@@ -110,7 +111,6 @@
-from tokenspeed.runtime.models.llama import LlamaMLP
@@ -1112,7 +1112,7 @@ def beam_moe_agreement(mapping: Any, decision: tuple) -> None:
-class BeamMLP(LlamaMLP):
+class BeamMLP(GatedMLP):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +10/-6
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2986 - refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP

- Link: https://github.com/lightseekorg/tokenspeed/pull/2986
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `17f57c78a666`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +197/-270, 828 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +1/-1 (2 lines); hunks: -1320,7 +1320,7 @@ def resolve_mlp(self, prefix: str):; symbols: resolve_mlp, touching `resolve_mlp`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +1/-1 (2 lines); hunks: -1320,7 +1320,7 @@ def resolve_mlp(self, prefix: str):; symbols: resolve_mlp
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1320,7 +1320,7 @@ def resolve_mlp(self, prefix: str):
-                activation=gated_activation(self.config.hidden_act),
+                activation=gated_activation(self.config.hidden_act, swiglu_limit=None),
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3022 - refactor(models): run MiniMax-M3's final norm on CommManager

- Link: https://github.com/lightseekorg/tokenspeed/pull/3022
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `43219f393ee5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +30/-51, 170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +1/-3 (4 lines); hunks: -1408,10 +1408,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +1/-3 (4 lines); hunks: -1408,10 +1408,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1408,10 +1408,8 @@ def __init__(
-        # The final norm consumes the last layer's raw MLP pair; the shared
-        # constructor built a plain norm and its final-norm op, both re-resolved.
+        # The final norm consumes the last layer's raw MLP pair.
-        self._final_norm_op = self._build_final_norm_op()
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +1/-3
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3146 - perf(beam): run the fused SSMax Q/K norm at TP2 and TP4

- Link: https://github.com/lightseekorg/tokenspeed/pull/3146
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py`; associated commits `2e9bd72d0452`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +21/-19, 83 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +6/-5 (11 lines); hunks: -21,10 +21,10; -119,7 +119,8 @@ def _qk(tokens=8, heads=(6, 1), head_dim=128, eps=EPS, chang...; symbols: _qk, touching `_qk`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/qk_rmsnorm_ssmax.py` modified +12/-11 (23 lines); hunks: -50,15 +50,16; -120,9 +121,9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/README.md` modified +3/-3 (6 lines); hunks: -38,7 +38,7 @@ CUDA-graph capture).; -59,8 +59,8 @@ safety of the in-kernel load); the operator guard states the f....
- Code diff details:
  - `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +6/-5 (11 lines); hunks: -21,10 +21,10; -119,7 +119,8 @@ def _qk(tokens=8, heads=(6, 1), head_dim=128, eps=EPS, chang...; symbols: _qk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/qk_rmsnorm_ssmax.py` modified +12/-11 (23 lines); hunks: -50,15 +50,16; -120,9 +121,9
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/README.md` modified +3/-3 (6 lines); hunks: -38,7 +38,7 @@ CUDA-graph capture).; -59,8 +59,8 @@ safety of the in-kernel load); the operator guard states the f...
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py
@@ -21,10 +21,10 @@
-where its host guard admits the call (Beam's TP1 and TP8 head pairs on NVIDIA SM90
-to SM103), the torch kernel everywhere else (other TP sizes and platforms), and a
-by-name call outside the guard raises instead of falling back. The kernels' byte
-equality is ``test/nvidia/ops/layernorm/test_beam_norms_cuda.py``.
+where its host guard admits the call (Beam's TP1, TP2, TP4 and TP8 head pairs on
+NVIDIA SM90 to SM103), the torch kernel everywhere else (other TP sizes and
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/qk_rmsnorm_ssmax.py
@@ -50,15 +50,16 @@
-  column views or contiguous tensors), the head pairs ``(48, 8)`` and ``(6, 1)``
-  of head dimension 128, contiguous BF16 ``[128]`` weights, a contiguous int32 /
-  int64 ``[tokens]`` positions vector, a finite positive ``eps``, ``tokens > 0``
-  and one CUDA device. Ranked selection picks it wherever its traits admit the
-  call and keeps ``torch_qk_rmsnorm_ssmax`` everywhere else; reached by name it
-  raises on any other call (:func:`qk_rmsnorm_ssmax_rejection`), an empty batch
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/README.md
@@ -38,7 +38,7 @@ CUDA-graph capture).
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +6/-5
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/qk_rmsnorm_ssmax.py` modified +12/-11; `tokenspeed-kernel/python/tokenspeed_kernel/ops/layernorm/README.md` modified +3/-3
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3151 - perf(kernel): prefer the BF16x3 FP32 GEMM for split weights

- Link: https://github.com/lightseekorg/tokenspeed/pull/3151
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `76ef4aac8363`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +48/-71, 250 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +4/-3 (7 lines); hunks: -825,9 +825,10 @@ def process_weights_after_loading(self, layer: nn.Module) -...; symbols: process_weights_after_loading, forward, touching `process_weights_after_loading, forward`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +4/-3 (7 lines); hunks: -825,9 +825,10 @@ def process_weights_after_loading(self, layer: nn.Module) -...; symbols: process_weights_after_loading, forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -825,9 +825,10 @@ def process_weights_after_loading(self, layer: nn.Module) -> None:
-        # FP32 row-CTA kernel up to 16 rows, the FP32 CUDA-core leaf from 17 to
-        # 96 rows, the BF16x3 tensor-core kernel on the weight split from 97
-        # rows, Torch's FP32 matmul where no kernel takes the call.
+        # FP32 row-CTA kernel up to 16 rows, the BF16x3 tensor-core kernel on
+        # the weight split from 17 rows, the FP32 CUDA-core kernel from 17 to
+        # 96 rows where no split is made (past SM103), Torch's FP32 matmul
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +4/-3
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3158 - perf(beam): run the BF16 Q/K/V and output gate projections as one GEMM

- Link: https://github.com/lightseekorg/tokenspeed/pull/3158
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_numerics.py`; associated commits `eeaf3d66caf0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +57/-3, 118 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +38/-3 (41 lines); hunks: -71,6 +71,7; -485,6 +486,19 @@ def _dynamic_fp8_channel_linear(layer: nn.Module) -> bool:; symbols: _dynamic_fp8_channel_linear, _plain_bf16_linear, BeamAttention, __init__, touching `_dynamic_fp8_channel_linear, _plain_bf16_linear, BeamAttention`; `test/runtime/models/test_beam_numerics.py` modified +19/-0 (19 lines); hunks: -380,6 +380,25 @@ def rotate(x):; symbols: rotate, test_the_bf16_qkv_and_gate_projections_run_as_one_gemm, test_shared_dense_router_and_moe, touching `rotate, test_the_bf16_qkv_and_gate_projections_run_as_one_gemm, test_shared_dense_router_and_moe`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +38/-3 (41 lines); hunks: -71,6 +71,7; -485,6 +486,19 @@ def _dynamic_fp8_channel_linear(layer: nn.Module) -> bool:; symbols: _dynamic_fp8_channel_linear, _plain_bf16_linear, BeamAttention, __init__
  - `test/runtime/models/test_beam_numerics.py` modified +19/-0 (19 lines); hunks: -380,6 +380,25 @@ def rotate(x):; symbols: rotate, test_the_bf16_qkv_and_gate_projections_run_as_one_gemm, test_shared_dense_router_and_moe
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -71,6 +71,7 @@
+from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod
@@ -485,6 +486,19 @@ def _dynamic_fp8_channel_linear(layer: nn.Module) -> bool:
+def _plain_bf16_linear(layer: nn.Module, input_size: int) -> bool:
+    """An unquantized BF16 linear without bias on the registry's GEMM, with its
+    loaded contiguous ``[N, input_size]`` weight."""
+    return (
diff -- test/runtime/models/test_beam_numerics.py
@@ -380,6 +380,25 @@ def rotate(x):
+def test_the_bf16_qkv_and_gate_projections_run_as_one_gemm(loaded):
+    """Unquantized Q/K/V and output gate weights become views of one buffer:
+    one GEMM gives both projections' outputs, and a write to either
+    projection's weight reaches it, as weight updates do."""
+    model, _ = loaded
+    attention = model.model.layers[0].self_attn
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +38/-3
  - tests: `test/runtime/models/test_beam_numerics.py` modified +19/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3228 - feat(sampling): sample vocab-sharded logits with sonic under TP

- Link: https://github.com/lightseekorg/tokenspeed/pull/3228
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_numerics.py`; associated commits `20aa3abaedde`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +1648/-155, 2244 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_beam_numerics.py` modified +23/-0 (23 lines); hunks: -459,6 +459,29 @@ def test_logits_projection_and_softcap_dtypes(loaded, softc...; symbols: test_logits_projection_and_softcap_dtypes, test_a_vocab_shard_is_capped_as_its_slice_of_the_whole_rows, test_logits_processor_fuses_argmax_only_without_softcap, touching `test_logits_projection_and_softcap_dtypes, test_a_vocab_shard_is_capped_as_its_slice_of_the_whole_rows, test_logits_processor_fuses_argmax_only_without_softcap`; `python/tokenspeed/runtime/models/beam.py` modified +13/-1 (14 lines); hunks: -1533,7 +1533,19 @@ def fuse_argmax(self) -> None:; symbols: fuse_argmax, _get_logits, sampled_shard_dtype, sampled_vocab_shard, touching `fuse_argmax, _get_logits, sampled_shard_dtype`.
- Code diff details:
  - `test/runtime/models/test_beam_numerics.py` modified +23/-0 (23 lines); hunks: -459,6 +459,29 @@ def test_logits_projection_and_softcap_dtypes(loaded, softc...; symbols: test_logits_projection_and_softcap_dtypes, test_a_vocab_shard_is_capped_as_its_slice_of_the_whole_rows, test_logits_processor_fuses_argmax_only_without_softcap
  - `python/tokenspeed/runtime/models/beam.py` modified +13/-1 (14 lines); hunks: -1533,7 +1533,19 @@ def fuse_argmax(self) -> None:; symbols: fuse_argmax, _get_logits, sampled_shard_dtype, sampled_vocab_shard
- Key code excerpts:

```diff
diff -- test/runtime/models/test_beam_numerics.py
@@ -459,6 +459,29 @@ def test_logits_projection_and_softcap_dtypes(loaded, softcap):
+@pytest.mark.parametrize("softcap", [None, 30.0])
+def test_a_vocab_shard_is_capped_as_its_slice_of_the_whole_rows(loaded, softcap):
+    # A sampler reading each rank's vocabulary shard sees the capped rows' slice.
+    model, weights = loaded
+    config = copy(model.config)
+    config.final_logit_softcapping = softcap
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1533,7 +1533,19 @@ def fuse_argmax(self) -> None:
-        logits = super()._get_logits(*args, **kwargs)
+        return self._capped(super()._get_logits(*args, **kwargs))
+    def sampled_shard_dtype(self, lm_head: Any) -> torch.dtype:
+        # The cap turns a shard fp32, as it turns whole rows.
+        if self.beam_softcap is None:
+            return super().sampled_shard_dtype(lm_head)
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_beam_numerics.py` modified +23/-0
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +13/-1
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3098 - feat(lm-head): support tensor parallel heads across attention DP groups

- Link: https://github.com/lightseekorg/tokenspeed/pull/3098
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `07f628c8d427`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +1121/-157, 2146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +1/-0 (1 lines); hunks: -1522,6 +1522,7 @@ def __init__(self, config: Any, mapping: Any) -> None:; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +1/-0 (1 lines); hunks: -1522,6 +1522,7 @@ def __init__(self, config: Any, mapping: Any) -> None:; symbols: __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1522,6 +1522,7 @@ def __init__(self, config: Any, mapping: Any) -> None:
+            attn_tp_size=tp.tp_size,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3466 - perf(beam): fuse prefill sandwich boundaries in workspace-sized row slices

- Link: https://github.com/lightseekorg/tokenspeed/pull/3466
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam_sandwich_fusion.py`; associated commits `4d230d34c22d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +125/-72, 353 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` modified +8/-8 (16 lines); hunks: -29,12 +29,13; -261,6 +262,5 @@ def install_beam_sandwich_fusion(model: Any) -> None:; symbols: install_beam_sandwich_fusion, touching `install_beam_sandwich_fusion`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` modified +8/-8 (16 lines); hunks: -29,12 +29,13; -261,6 +262,5 @@ def install_beam_sandwich_fusion(model: Any) -> None:; symbols: install_beam_sandwich_fusion
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam_sandwich_fusion.py
@@ -29,12 +29,13 @@
-through. The helper fuses the call into one MNNVL launch where the group's
-workspace serves it; elsewhere it runs the all-reduce and the two Triton norms
-the option-off forward runs, with the same arguments, so such a call equals the
-option-off boundary bit for bit. A fused call differs from it only in
-summation order: the two sums of squares, and the all-reduce sum where the
-option-off all-reduce does not take the MNNVL path (IPC, NCCL).
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam_sandwich_fusion.py` modified +8/-8
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/beam_sandwich_fusion.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3486 - docs: require kernels to generalize beyond example configurations

- Link: https://github.com/lightseekorg/tokenspeed/pull/3486
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_numerics.py`, `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py`, `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py`; associated commits `fafc93e6bf85`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +89/-93, 602 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +4/-8 (12 lines); hunks: -133,13 +133,9; -852,7 +848,7 @@ def __init__(self, config: Any, prefix: str, correction_bias...; symbols: beam_kernels, __init__, process_weights_after_loading, forward, touching `beam_kernels, __init__, process_weights_after_loading`; `test/runtime/models/test_beam_numerics.py` modified +4/-7 (11 lines); hunks: -228,19 +228,16 @@ def test_the_route_weights_are_fp32_and_take_the_routed_sc...; -455,7 +452,7 @@ def test_logits_projection_and_softcap_dtypes(loaded, softcap):; symbols: test_the_route_weights_are_fp32_and_take_the_routed_scale_once, test_beams_kernels_serve_nvidia_sm90_to_sm103, test_beams_kernels_serve_nvidia_sm90_and_newer, test_logits_projection_and_softcap_dtypes, touching `test_the_route_weights_are_fp32_and_take_the_routed_scale_once, test_beams_kernels_serve_nvidia_sm90_to_sm103, test_beams_kernels_serve_nvidia_sm90_and_newer`; `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py` modified +6/-6 (12 lines); hunks: -61,13 +61,13; -450,7 +450,7 @@ def _qk(name: str | None, inputs) -> tuple[torch.Tensor, tor...; symbols: _qk, test_qk_triton_equals_torch_byte_for_byte, test_qk_graph_replay_follows_live_inputs, touching `_qk, test_qk_triton_equals_torch_byte_for_byte, test_qk_graph_replay_follows_live_inputs`; `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +3/-3 (6 lines); hunks: -22,7 +22,7; -74,13 +74,13 @@ def _on_cuda(arguments: tuple) -> tuple:; symbols: _on_cuda, platforms, touching `_on_cuda, platforms`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +4/-8 (12 lines); hunks: -133,13 +133,9; -852,7 +848,7 @@ def __init__(self, config: Any, prefix: str, correction_bias...; symbols: beam_kernels, __init__, process_weights_after_loading, forward
  - `test/runtime/models/test_beam_numerics.py` modified +4/-7 (11 lines); hunks: -228,19 +228,16 @@ def test_the_route_weights_are_fp32_and_take_the_routed_sc...; -455,7 +452,7 @@ def test_logits_projection_and_softcap_dtypes(loaded, softcap):; symbols: test_the_route_weights_are_fp32_and_take_the_routed_scale_once, test_beams_kernels_serve_nvidia_sm90_to_sm103, test_beams_kernels_serve_nvidia_sm90_and_newer, test_logits_projection_and_softcap_dtypes
  - `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py` modified +6/-6 (12 lines); hunks: -61,13 +61,13; -450,7 +450,7 @@ def _qk(name: str | None, inputs) -> tuple[torch.Tensor, tor...; symbols: _qk, test_qk_triton_equals_torch_byte_for_byte, test_qk_graph_replay_follows_live_inputs
  - `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +3/-3 (6 lines); hunks: -22,7 +22,7; -74,13 +74,13 @@ def _on_cuda(arguments: tuple) -> tuple:; symbols: _on_cuda, platforms
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -133,13 +133,9 @@
-    """Whether Beam's Triton kernels serve its calls: NVIDIA SM90 to SM103, where
-    each was checked byte for byte against the Torch statements it replaces.
-    Elsewhere Beam runs the statements. Beam's vendor defaults
-    (``beam_default_platform``) keep their own SM100 to SM103 range."""
+    """Whether Beam's generic Triton kernels support this platform."""
-    in_range = ArchVersion(9, 0) <= platform.arch_version <= ArchVersion(10, 3)
diff -- test/runtime/models/test_beam_numerics.py
@@ -228,19 +228,16 @@ def test_the_route_weights_are_fp32_and_take_the_routed_scale_once():
-def test_beams_kernels_serve_nvidia_sm90_to_sm103():
-    """Beam calls its Triton kernels on the NVIDIA architectures their CUDA tests
-    checked byte for byte against the statements, and runs the statements on
-    every other platform."""
+def test_beams_kernels_serve_nvidia_sm90_and_newer():
-            ("nvidia", ArchVersion(10, 7), False),
diff -- tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py
@@ -61,13 +61,13 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +4/-8
  - tests: `test/runtime/models/test_beam_numerics.py` modified +4/-7; `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py` modified +6/-6; `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_numerics.py`, `tokenspeed-kernel/test/nvidia/ops/layernorm/test_beam_norms_cuda.py`, `tokenspeed-kernel/test/ops/layernorm/test_beam_norms.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4162 - fix(comm): fuse the layer-boundary all-reduce by the producer's layout

- Link: https://github.com/lightseekorg/tokenspeed/pull/4162
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `86701a2dccde`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +254/-12, 353 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +1/-1 (2 lines); hunks: -1248,7 +1248,7 @@ def _unfused_add_norm(; symbols: _unfused_add_norm, use_all_reduce_norm_fusion, touching `_unfused_add_norm, use_all_reduce_norm_fusion`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +1/-1 (2 lines); hunks: -1248,7 +1248,7 @@ def _unfused_add_norm(; symbols: _unfused_add_norm, use_all_reduce_norm_fusion
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1248,7 +1248,7 @@ def _unfused_add_norm(
-    def use_all_reduce_norm_fusion(self) -> bool:
+    def use_all_reduce_norm_fusion(self, is_moe: bool) -> bool:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4158 - feat(moe): fuse the router and the shared expert into MoEBlock

- Link: https://github.com/lightseekorg/tokenspeed/pull/4158
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `add736c8c0ea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +541/-19, 712 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/beam.py` modified +2/-0 (2 lines); hunks: -894,6 +894,8 @@ def __init__(self, config: Any, mapping: Any, layer_id: int,...; symbols: __init__, _init_moe, touching `__init__, _init_moe`.
- Code diff details:
  - `python/tokenspeed/runtime/models/beam.py` modified +2/-0 (2 lines); hunks: -894,6 +894,8 @@ def __init__(self, config: Any, mapping: Any, layer_id: int,...; symbols: __init__, _init_moe
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -894,6 +894,8 @@ def __init__(self, config: Any, mapping: Any, layer_id: int, prefix: str) -> Non
+        # The fused router would skip the callback installed above.
+        self.router_topk_fused = False
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/beam.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4278 - docs: refactor user guides and navigation

- Link: https://github.com/lightseekorg/tokenspeed/pull/4278
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/beam.md`; associated commits `ceb785fa68af`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 115 files, +13110/-7197, 21077 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/recipes/beam.md` added +194/-0 (194 lines); hunks: -0,0 +1,194.
- Code diff details:
  - `docs/recipes/beam.md` added +194/-0 (194 lines); hunks: -0,0 +1,194
- Key code excerpts:

```diff
diff -- docs/recipes/beam.md
@@ -0,0 +1,194 @@
+# Beam
+Beam (`model_type=beam`, `BeamForCausalLM`) is a mixture-of-experts model
+with 52 decoder layers: 9 full-attention layers and 43 sliding-window layers
+with a 512-token window. Use this recipe to serve Beam on supported NVIDIA
+hardware or AMD gfx950.
+## Serve Beam on NVIDIA
```

- Extracted files (not manually reviewed):
  - docs: `docs/recipes/beam.md` added +194/-0
- Risk and verification: The matched documentation or recipe is in `docs/recipes/beam.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #4298 - docs: select hardware in each model recipe to generate its launch command

- Link: https://github.com/lightseekorg/tokenspeed/pull/4298
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/beam.md`; associated commits `82ee387c1597`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +810/-1708, 3743 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/recipes/beam.md` modified +39/-75 (114 lines); hunks: -5,6 +5,18 @@ with 52 decoder layers: 9 full-attention layers and 43 sliding-...; -45,43 +57,20 @@ SM100 to SM103..
- Code diff details:
  - `docs/recipes/beam.md` modified +39/-75 (114 lines); hunks: -5,6 +5,18 @@ with 52 decoder layers: 9 full-attention layers and 43 sliding-...; -45,43 +57,20 @@ SM100 to SM103.
- Key code excerpts:

```diff
diff -- docs/recipes/beam.md
@@ -5,6 +5,18 @@ with 52 decoder layers: 9 full-attention layers and 43 sliding-window layers
+## Launch the server
+Select your hardware and the features you need. For the 2-node NVIDIA
+configuration, also select the node: only `--node-rank` differs between the
+nodes. The builder prints the launch command and the request that verifies
+the server. Hardware without a command for this model is unavailable.
+<RecipeBuilder :models="['beam']" />
```

- Extracted files (not manually reviewed):
  - docs: `docs/recipes/beam.md` modified +39/-75
- Risk and verification: The matched documentation or recipe is in `docs/recipes/beam.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #3894 - perf(dsv41,moe): add gated BF16 MegaGate routing, MegaMHC staging, and Triton expert load recording

- Link: https://github.com/lightseekorg/tokenspeed/pull/3894
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_moe_quant.py`; associated commits `a6e01eda441d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 87 files, +4525/-283, 6994 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_beam_moe_quant.py` modified +10/-1 (11 lines); hunks: -313,7 +313,16 @@ def test_ep8_rank_hands_global_routes_and_its_expert_offset...; symbols: test_ep8_rank_hands_global_routes_and_its_expert_offset_to_the_kernel, touching `test_ep8_rank_hands_global_routes_and_its_expert_offset_to_the_kernel`; `python/tokenspeed/runtime/models/beam.py` modified +1/-0 (1 lines); hunks: -1086,6 +1086,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `test/runtime/models/test_beam_moe_quant.py` modified +10/-1 (11 lines); hunks: -313,7 +313,16 @@ def test_ep8_rank_hands_global_routes_and_its_expert_offset...; symbols: test_ep8_rank_hands_global_routes_and_its_expert_offset_to_the_kernel
  - `python/tokenspeed/runtime/models/beam.py` modified +1/-0 (1 lines); hunks: -1086,6 +1086,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- test/runtime/models/test_beam_moe_quant.py
@@ -313,7 +313,16 @@ def test_ep8_rank_hands_global_routes_and_its_expert_offset_to_the_kernel(
-    assert layer(hidden, routes, num_global_tokens=3, max_num_tokens_per_gpu=3) is out
+    assert (
+        layer(
+            hidden,
+            routes,
+            num_global_tokens=3,
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1086,6 +1086,7 @@ def forward(
+            routing_staged=False,
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_beam_moe_quant.py` modified +10/-1
  - runtime: `python/tokenspeed/runtime/models/beam.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_beam_moe_quant.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4450 - feat(model): serve Amazon Ergo MXFP4, BF16, and DSpark

- Link: https://github.com/lightseekorg/tokenspeed/pull/4450
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/beam_config.py`; associated commits `d0301812a2ea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 48 files, +3244/-181, 4117 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/configs/beam_config.py` modified +3/-14 (17 lines); hunks: -28,6 +28,8; -180,20 +182,7 @@ def cache_layer_types(self) -> list[str]:; symbols: cache_layer_types, mlp_only_layers, touching `cache_layer_types, mlp_only_layers`.
- Code diff details:
  - `python/tokenspeed/runtime/configs/beam_config.py` modified +3/-14 (17 lines); hunks: -28,6 +28,8; -180,20 +182,7 @@ def cache_layer_types(self) -> list[str]:; symbols: cache_layer_types, mlp_only_layers
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/configs/beam_config.py
@@ -28,6 +28,8 @@
+from tokenspeed.runtime.configs.attention import balanced_sliding_cache_groups
@@ -180,20 +182,7 @@ def cache_layer_types(self) -> list[str]:
-        sliding = self.layer_types.count("sliding_attention")
-        full = len(self.layer_types) - sliding
-        subgroups = -(-sliding // full) if full else 1
-        if subgroups <= 1:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/configs/beam_config.py` modified +3/-14
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/configs/beam_config.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4601 - refactor(models): run the Qwen3.5 and Qwen3-Omni backbones on the base loop

- Link: https://github.com/lightseekorg/tokenspeed/pull/4601
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `920e6af6a177`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +105/-254, 657 patch lines available.

- `python/tokenspeed/runtime/models/beam.py` modified +2/-3 (5 lines); hunks: -1443,8 +1443,6 @@ def __init__(; -1469,7 +1467,8 @@ def resolve_embed(self, config: Any, prefix: str):; symbols: __init__, resolve_embed, resolve_final_norm, resolve_norm

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1443,8 +1443,6 @@ def __init__(
-        # The final norm consumes the last layer's raw MLP pair.
-        self.norm = self.resolve_final_norm(config)
@@ -1469,7 +1467,8 @@ def resolve_embed(self, config: Any, prefix: str):
-    def resolve_final_norm(self, config: Any):
+    def resolve_norm(self, config: Any):
+        # The final norm consumes the last layer's raw MLP pair.
```

### PR #4676 - perf(dsv41): overlap the MoE shared expert with routing under HIP graphs

- Link: https://github.com/lightseekorg/tokenspeed/pull/4676
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `bb3cf34aa8e4`
- Generated inventory (not a manual audit): GitHub files API, 24 files, +105/-52, 506 patch lines available.

- `python/tokenspeed/runtime/models/beam.py` modified +3/-1 (4 lines); hunks: -1069,7 +1069,9 @@ def forward(; symbols: forward

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1069,7 +1069,9 @@ def forward(
-            enable=get_is_cuda_graph_phase(), overlap=get_is_capture_mode()
+            enable=get_is_cuda_graph_phase(),
+            overlap=get_is_capture_mode(),
+            hip_graph=False,
```

### PR #4706 - Revert "perf(dsv41): overlap the MoE shared expert with routing under HIP graphs"

- Link: https://github.com/lightseekorg/tokenspeed/pull/4706
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `28f7fd59add6`
- Generated inventory (not a manual audit): GitHub files API, 24 files, +52/-105, 506 patch lines available.

- `python/tokenspeed/runtime/models/beam.py` modified +1/-3 (4 lines); hunks: -1069,9 +1069,7 @@ def forward(; symbols: forward

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1069,9 +1069,7 @@ def forward(
-            enable=get_is_cuda_graph_phase(),
-            overlap=get_is_capture_mode(),
-            hip_graph=False,
+            enable=get_is_cuda_graph_phase(), overlap=get_is_capture_mode()
```

### PR #4805 - fix(lm-head): gather a head sharded over attention TP under attention DP

- Link: https://github.com/lightseekorg/tokenspeed/pull/4805
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `f6acc8e2f35b`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +127/-6, 179 patch lines available.

- `python/tokenspeed/runtime/models/beam.py` modified +3/-1 (4 lines); hunks: -1521,7 +1521,9 @@ def __init__(self, config: Any, mapping: Any) -> None:; symbols: __init__

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1521,7 +1521,9 @@ def __init__(self, config: Any, mapping: Any) -> None:
-            dp_lm_head_tp=False,
+            # The head stays sharded over the attention TP group under
+            # attention DP, so that group gathers the vocabulary.
+            dp_lm_head_tp=tp.has_dp and tp.has_tp,
```

### PR #4829 - docs(recipes): state shared builder and MI355X guidance once

- Link: https://github.com/lightseekorg/tokenspeed/pull/4829
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/beam.md`; associated commits `f9ac72de89a3`
- Generated inventory (not a manual audit): GitHub files API, 20 files, +168/-444, 1022 patch lines available.

- `docs/recipes/beam.md` modified +1/-7 (8 lines); hunks: -7,16 +7,10 @@ hardware or AMD gfx950.

```diff
diff -- docs/recipes/beam.md
@@ -7,16 +7,10 @@ hardware or AMD gfx950.
-Select your hardware and the features you need. For the 2-node NVIDIA
-configuration, also select the node: only `--node-rank` differs between the
-nodes. The builder prints the launch command and the request that verifies
-the server. Hardware without a command for this model is unavailable.
+Select your hardware and the features you need.
-Replace the checkpoint placeholders with local checkpoint paths. A ready
```

### PR #4841 - docs(recipes): tell GB200 trays from B200 nodes in the builder

- Link: https://github.com/lightseekorg/tokenspeed/pull/4841
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/beam.md`; associated commits `c77be6af9b0d`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +168/-97, 439 patch lines available.

- `docs/recipes/beam.md` modified +10/-5 (15 lines); hunks: -18,8 +18,13 @@ checkpoint's own quantization configuration selects the path,...; -55,15 +60,15 @@ The first start on a fresh machine tunes kernels for 30 to 4...

```diff
diff -- docs/recipes/beam.md
@@ -18,8 +18,13 @@ checkpoint's own quantization configuration selects the path, with no flag.
-The NVIDIA recipe runs one TP8 replica over two 4-GPU nodes, as in the recipe's
-GB200 measurements. Serving requires `--dtype bfloat16`.
+The NVIDIA recipe runs one TP8 replica over two 4-GPU GB200 or GB300 trays,
+as in the recipe's GB200 measurements. Each tray takes its own launch command
+with the distributed-launch flags. A B200 or B300 node holds all 8 GPUs
+itself, so its builder configuration, **1 B200 node × 8 GPUs** or
```

### PR #4846 - docs(recipes): restructure the model recipes and state shared guidance once

- Link: https://github.com/lightseekorg/tokenspeed/pull/4846
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/beam.md`; associated commits `6960df73ab3f`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +1340/-1829, 3770 patch lines available.

- `docs/recipes/beam.md` modified +67/-117 (184 lines); hunks: -1,157 +1,107

```diff
diff -- docs/recipes/beam.md
@@ -1,157 +1,107 @@
-Beam (`model_type=beam`, `BeamForCausalLM`) is a mixture-of-experts model
-with 52 decoder layers: 9 full-attention layers and 43 sliding-window layers
-with a 512-token window. Use this recipe to serve Beam on supported NVIDIA
-hardware or AMD gfx950.
+This recipe serves Beam (`model_type=beam`, `BeamForCausalLM`) on supported
+NVIDIA hardware or AMD gfx950. Beam is a mixture-of-experts model with 52
```

### PR #4847 - docs(recipes): use Hub model IDs instead of placeholder paths

- Link: https://github.com/lightseekorg/tokenspeed/pull/4847
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/beam.md`; associated commits `af2b801c532d`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +41/-43, 168 patch lines available.

- `docs/recipes/beam.md` modified +4/-3 (7 lines); hunks: -13,9 +13,10 @@ decoder layers: 9 full-attention layers and 43 sliding-window...

```diff
diff -- docs/recipes/beam.md
@@ -13,9 +13,10 @@ decoder layers: 9 full-attention layers and 43 sliding-window layers with a
-- Stage the target checkpoint, and for speculative decoding the
-  `reflection/Beam-1.0-501B-A23B-DFlash2` drafter at revision `8d26c952`, in a
-  local directory. Use the same path on every node.
+- The commands load the target checkpoint and the
+  `reflection/Beam-1.0-501B-A23B-DFlash2` drafter from the Hugging Face Hub;
+  the drafter was validated at revision `8d26c952`. To serve local copies,
```

### PR #4871 - docs: align page titles and headings

- Link: https://github.com/lightseekorg/tokenspeed/pull/4871
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/beam.md`; associated commits `982a635a2885`
- Generated inventory (not a manual audit): GitHub files API, 38 files, +68/-46, 460 patch lines available.

- `docs/recipes/beam.md` modified +1/-1 (2 lines); hunks: -8,7 +8,7 @@ decoder layers: 9 full-attention layers and 43 sliding-window la...

```diff
diff -- docs/recipes/beam.md
@@ -8,7 +8,7 @@ decoder layers: 9 full-attention layers and 43 sliding-window layers with a
-  [Getting started](../guides/getting-started.md).
+  [Get started with TokenSpeed](../guides/getting-started.md).
```

### PR #4444 - refactor(models): share EAGLE3/DFLASH aux capture through a mixin with clearer capture-id errors

- Link: https://github.com/lightseekorg/tokenspeed/pull/4444
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `344cf2183ae9`
- Generated inventory (not a manual audit): GitHub files API, 16 files, +782/-116, 1205 patch lines available.

- `python/tokenspeed/runtime/models/beam.py` modified +2/-2 (4 lines); hunks: -103,6 +103,7; -1583,9 +1584,8 @@ def __call__(; symbols: __call__, BeamForCausalLM, __init__

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -103,6 +103,7 @@
+    AuxCaptureCausalLMMixin,
@@ -1583,9 +1584,8 @@ def __call__(
-class BeamForCausalLM(BaseCausalLM):
+class BeamForCausalLM(AuxCaptureCausalLMMixin, BaseCausalLM):
-    supports_aux_capture = True
```

### PR #5107 - perf(dspark): greedy point proposals and a vocab-shard Markov walk

- Link: https://github.com/lightseekorg/tokenspeed/pull/5107
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`; associated commits `c711cbe4d9fa`
- Generated inventory (not a manual audit): GitHub files API, 14 files, +1345/-59, 1670 patch lines available.

- `python/tokenspeed/runtime/models/beam.py` modified +4/-0 (4 lines); hunks: -1537,6 +1537,10 @@ def fuse_argmax(self) -> None:; symbols: fuse_argmax, _get_logits, gathers_shard_projections, sampled_shard_dtype

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -1537,6 +1537,10 @@ def fuse_argmax(self) -> None:
+    def gathers_shard_projections(self, lm_head: Any) -> bool:
+        # The cap runs on the gathered logits, after the projection.
+        return self.beam_softcap is None and super().gathers_shard_projections(lm_head)
```

### PR #5090 - feat(glm-5.4): add glm5.4 serving support for blackwell and cdna4

- Link: https://github.com/lightseekorg/tokenspeed/pull/5090
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/beam.py`, `test/runtime/models/test_beam_amd_fp8.py`; associated commits `5c1a35113224`
- Generated inventory (not a manual audit): GitHub files API, 180 files, +20276/-1259, 26867 patch lines available.

- `python/tokenspeed/runtime/models/beam.py` modified +4/-1 (5 lines); hunks: -914,6 +914,7 @@ def _init_moe(; -1405,7 +1406,9 @@ def forward(; symbols: _init_moe, forward
- `test/runtime/models/test_beam_amd_fp8.py` modified +3/-1 (4 lines); hunks: -537,7 +537,9 @@ def test_unfused_beam_boundaries_keep_the_owned_depth_scale_...; symbols: test_unfused_beam_boundaries_keep_the_owned_depth_scale_pair

```diff
diff -- python/tokenspeed/runtime/models/beam.py
@@ -914,6 +914,7 @@ def _init_moe(
+            float32_router_logits=False,
@@ -1405,7 +1406,9 @@ def forward(
-            hidden_states, residual = comm.input_reduce_norm(hidden_states, residual)
+            hidden_states, residual = comm.input_reduce_norm(
+                hidden_states, residual, ctx=None
+            )
diff -- test/runtime/models/test_beam_amd_fp8.py
@@ -537,7 +537,9 @@ def test_unfused_beam_boundaries_keep_the_owned_depth_scale_pair(
-        output, residual_out = layer.comm_manager.input_reduce_norm(hidden, residual)
+        output, residual_out = layer.comm_manager.input_reduce_norm(
+            hidden, residual, ctx=None
+        )
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
