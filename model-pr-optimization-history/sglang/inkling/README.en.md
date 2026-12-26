# SGLang Inkling Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` | [#51926](https://github.com/sgl-project/sglang/pull/51926), [#51927](https://github.com/sgl-project/sglang/pull/51927), [#51930](https://github.com/sgl-project/sglang/pull/51930), [#52042](https://github.com/sgl-project/sglang/pull/52042) |
| `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` | [#50185](https://github.com/sgl-project/sglang/pull/50185), [#50186](https://github.com/sgl-project/sglang/pull/50186), [#51927](https://github.com/sgl-project/sglang/pull/51927), [#52042](https://github.com/sgl-project/sglang/pull/52042), [#57461](https://github.com/sgl-project/sglang/pull/57461) |
| `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx` | [#34250](https://github.com/sgl-project/sglang/pull/34250), [#50185](https://github.com/sgl-project/sglang/pull/50185) |
| `docs/cookbook/autoregressive/ThinkingMachines/Inkling.mdx` | [#50185](https://github.com/sgl-project/sglang/pull/50185) |
| `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx` | [#51927](https://github.com/sgl-project/sglang/pull/51927), [#51953](https://github.com/sgl-project/sglang/pull/51953) |
| `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` | [#51926](https://github.com/sgl-project/sglang/pull/51926), [#51927](https://github.com/sgl-project/sglang/pull/51927), [#51953](https://github.com/sgl-project/sglang/pull/51953), [#52042](https://github.com/sgl-project/sglang/pull/52042) |
| `docs/src/snippets/configs/thinkingmachines/inkling-2-small-benchmarks.jsx` | [#50185](https://github.com/sgl-project/sglang/pull/50185) |
| `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` | [#50185](https://github.com/sgl-project/sglang/pull/50185), [#50187](https://github.com/sgl-project/sglang/pull/50187), [#53306](https://github.com/sgl-project/sglang/pull/53306), [#57461](https://github.com/sgl-project/sglang/pull/57461) |
| `docs/src/snippets/configs/thinkingmachines/inkling-benchmarks.jsx` | no retained PR matched this path |
| `docs/src/snippets/configs/thinkingmachines/inkling-small-benchmarks.jsx` | no retained PR matched this path |
| `docs/src/snippets/configs/thinkingmachines/inkling-small.jsx` | [#34250](https://github.com/sgl-project/sglang/pull/34250) |
| `docs/src/snippets/configs/thinkingmachines/inkling.jsx` | no retained PR matched this path |
| `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json` | [#51927](https://github.com/sgl-project/sglang/pull/51927), [#51953](https://github.com/sgl-project/sglang/pull/51953) |
| `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Small-MXFP8.json` | no retained PR matched this path |
| `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Small.json` | [#50187](https://github.com/sgl-project/sglang/pull/50187) |
| `python/sglang/cli/_commands/thinkingmachines--Inkling-NVFP4.json` | no retained PR matched this path |
| `python/sglang/cli/_commands/thinkingmachines--Inkling-Small-NVFP4.json` | no retained PR matched this path |
| `python/sglang/cli/_commands/thinkingmachines--Inkling-Small.json` | no retained PR matched this path |
| `python/sglang/cli/_commands/thinkingmachines--Inkling.json` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling/causal_conv1d.cuh` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling/draft_extend_sconv.cuh` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling/fused_decode_update.cuh` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling/gather_scatter_sconv.cuh` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling/inkling_all_reduce.cuh` | [#50526](https://github.com/sgl-project/sglang/pull/50526), [#51926](https://github.com/sgl-project/sglang/pull/51926) |
| `python/sglang/kernels/jit/csrc/inkling/inkling_ar_barrier.cuh` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling/inkling_ar_fused_decode.cuh` | [#57181](https://github.com/sgl-project/sglang/pull/57181) |
| `python/sglang/kernels/jit/csrc/inkling/inkling_ar_scattered_sconv.cuh` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling/inkling_attn_prologue_fused.cuh` | [#46577](https://github.com/sgl-project/sglang/pull/46577), [#57181](https://github.com/sgl-project/sglang/pull/57181) |
| `python/sglang/kernels/jit/csrc/inkling/inkling_rel_proj.cuh` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling/inkling_row_scale.cuh` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling/update_sconv_cache.cuh` | no retained PR matched this path |
| `python/sglang/kernels/jit/csrc/inkling2/exchange.cuh` | [#50526](https://github.com/sgl-project/sglang/pull/50526) |
| `python/sglang/kernels/jit/csrc/inkling2/gate_sink.cuh` | [#50524](https://github.com/sgl-project/sglang/pull/50524) |
| `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh` | [#53369](https://github.com/sgl-project/sglang/pull/53369), [#53370](https://github.com/sgl-project/sglang/pull/53370) |
| `python/sglang/kernels/jit/csrc/inkling2/moe_nvfp4_quant_lowm_sm120.cuh` | [#53370](https://github.com/sgl-project/sglang/pull/53370) |
| `python/sglang/kernels/jit/csrc/inkling2/moe_route_lowm_sm120.cuh` | [#53368](https://github.com/sgl-project/sglang/pull/53368) |
| `python/sglang/kernels/jit/csrc/inkling2/norm_ctrl_sm120.cuh` | [#53299](https://github.com/sgl-project/sglang/pull/53299) |
| `python/sglang/kernels/jit/csrc/inkling2/prologue.cuh` | [#50524](https://github.com/sgl-project/sglang/pull/50524), [#57181](https://github.com/sgl-project/sglang/pull/57181) |
| `python/sglang/kernels/jit/csrc/inkling2/rel_verify_mxfp8_sm120.cuh` | [#53301](https://github.com/sgl-project/sglang/pull/53301) |
| `python/sglang/kernels/jit/csrc/inkling2/route.cuh` | [#50525](https://github.com/sgl-project/sglang/pull/50525) |
| `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh` | [#50525](https://github.com/sgl-project/sglang/pull/50525), [#52630](https://github.com/sgl-project/sglang/pull/52630) |
| `python/sglang/kernels/jit/csrc/inkling2/routed_quant_sm120.cuh` | [#51926](https://github.com/sgl-project/sglang/pull/51926) |
| `python/sglang/kernels/jit/csrc/inkling2/routed_rows.cuh` | [#50525](https://github.com/sgl-project/sglang/pull/50525) |
| `python/sglang/kernels/jit/csrc/inkling2/sconv.cuh` | [#50524](https://github.com/sgl-project/sglang/pull/50524), [#53369](https://github.com/sgl-project/sglang/pull/53369), [#57181](https://github.com/sgl-project/sglang/pull/57181) |
| `python/sglang/kernels/jit/csrc/moe/inkling_gate_topk_renorm.cuh` | no retained PR matched this path |
| `python/sglang/kernels/ops/activation/inkling2_swiglu_quant_lowm_sm120.py` | [#53370](https://github.com/sgl-project/sglang/pull/53370) |
| `python/sglang/kernels/ops/attention/inkling2_attn.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524), [#51926](https://github.com/sgl-project/sglang/pull/51926), [#52726](https://github.com/sgl-project/sglang/pull/52726), [#53301](https://github.com/sgl-project/sglang/pull/53301) |
| `python/sglang/kernels/ops/attention/inkling2_attn_hip.py` | [#52726](https://github.com/sgl-project/sglang/pull/52726), [#58804](https://github.com/sgl-project/sglang/pull/58804) |
| `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524), [#52726](https://github.com/sgl-project/sglang/pull/52726), [#57181](https://github.com/sgl-project/sglang/pull/57181), [#58804](https://github.com/sgl-project/sglang/pull/58804) |
| `python/sglang/kernels/ops/attention/inkling2_attn_res.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524) |
| `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` | [#51926](https://github.com/sgl-project/sglang/pull/51926), [#53096](https://github.com/sgl-project/sglang/pull/53096), [#53302](https://github.com/sgl-project/sglang/pull/53302), [#54660](https://github.com/sgl-project/sglang/pull/54660), [#57624](https://github.com/sgl-project/sglang/pull/57624) |
| `python/sglang/kernels/ops/attention/inkling2_rel_verify_mxfp8_sm120.py` | [#53301](https://github.com/sgl-project/sglang/pull/53301) |
| `python/sglang/kernels/ops/attention/inkling2_vision_rope.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524) |
| `python/sglang/kernels/ops/attention/inkling_attn_prologue.py` | [#57181](https://github.com/sgl-project/sglang/pull/57181) |
| `python/sglang/kernels/ops/communication/inkling2_comm.py` | [#50526](https://github.com/sgl-project/sglang/pull/50526), [#51926](https://github.com/sgl-project/sglang/pull/51926) |
| `python/sglang/kernels/ops/communication/inkling_all_reduce.py` | [#50526](https://github.com/sgl-project/sglang/pull/50526), [#51926](https://github.com/sgl-project/sglang/pull/51926) |
| `python/sglang/kernels/ops/communication/inkling_ar_fused.py` | [#57181](https://github.com/sgl-project/sglang/pull/57181) |
| `python/sglang/kernels/ops/communication/inkling_ar_scattered_sconv.py` | no retained PR matched this path |
| `python/sglang/kernels/ops/elementwise/inkling2_loop.py` | [#51926](https://github.com/sgl-project/sglang/pull/51926), [#52751](https://github.com/sgl-project/sglang/pull/52751), [#58434](https://github.com/sgl-project/sglang/pull/58434) |
| `python/sglang/kernels/ops/elementwise/inkling2_residual_add.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524) |
| `python/sglang/kernels/ops/embeddings/inkling2_bilinear_interpolate.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524) |
| `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` | [#50525](https://github.com/sgl-project/sglang/pull/50525), [#51048](https://github.com/sgl-project/sglang/pull/51048), [#51888](https://github.com/sgl-project/sglang/pull/51888) |
| `python/sglang/kernels/ops/gemm/inkling2_grouped_sm120.py` | [#51926](https://github.com/sgl-project/sglang/pull/51926) |
| `python/sglang/kernels/ops/gemm/inkling2_linear.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524), [#51926](https://github.com/sgl-project/sglang/pull/51926), [#52727](https://github.com/sgl-project/sglang/pull/52727), [#54044](https://github.com/sgl-project/sglang/pull/54044), [#54493](https://github.com/sgl-project/sglang/pull/54493) |
| `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` | [#51302](https://github.com/sgl-project/sglang/pull/51302), [#51926](https://github.com/sgl-project/sglang/pull/51926), [#52727](https://github.com/sgl-project/sglang/pull/52727), [#52751](https://github.com/sgl-project/sglang/pull/52751), [#55606](https://github.com/sgl-project/sglang/pull/55606) |
| `python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py` | [#53369](https://github.com/sgl-project/sglang/pull/53369), [#53370](https://github.com/sgl-project/sglang/pull/53370) |
| `python/sglang/kernels/ops/gemm/inkling2_mxfp8.py` | [#50525](https://github.com/sgl-project/sglang/pull/50525), [#51048](https://github.com/sgl-project/sglang/pull/51048) |
| `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py` | [#50525](https://github.com/sgl-project/sglang/pull/50525), [#51048](https://github.com/sgl-project/sglang/pull/51048), [#51888](https://github.com/sgl-project/sglang/pull/51888), [#52727](https://github.com/sgl-project/sglang/pull/52727) |
| `python/sglang/kernels/ops/gemm/inkling_rel_proj.py` | no retained PR matched this path |
| `python/sglang/kernels/ops/layernorm/inkling2_attn_res_1pass_hip.py` | [#55905](https://github.com/sgl-project/sglang/pull/55905) |
| `python/sglang/kernels/ops/layernorm/inkling2_attn_res_decode.hip` | [#55905](https://github.com/sgl-project/sglang/pull/55905) |
| `python/sglang/kernels/ops/layernorm/inkling2_attn_res_decode_hip.py` | [#55905](https://github.com/sgl-project/sglang/pull/55905) |
| `python/sglang/kernels/ops/layernorm/inkling2_cute_utils.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524) |
| `python/sglang/kernels/ops/layernorm/inkling2_norm_ctrl_sm120.py` | [#53299](https://github.com/sgl-project/sglang/pull/53299) |
| `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py` | [#52728](https://github.com/sgl-project/sglang/pull/52728), [#54044](https://github.com/sgl-project/sglang/pull/54044), [#55905](https://github.com/sgl-project/sglang/pull/55905) |
| `python/sglang/kernels/ops/layernorm/inkling2_qk_l2_clip.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524) |
| `python/sglang/kernels/ops/layernorm/inkling2_rms_norm.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524) |
| `python/sglang/kernels/ops/mamba/inkling2_sconv.py` | [#50524](https://github.com/sgl-project/sglang/pull/50524), [#52728](https://github.com/sgl-project/sglang/pull/52728), [#53369](https://github.com/sgl-project/sglang/pull/53369), [#57181](https://github.com/sgl-project/sglang/pull/57181) |
| `python/sglang/kernels/ops/mamba/inkling_sconv.py` | no retained PR matched this path |
| `python/sglang/kernels/ops/mamba/inkling_sconv_triton.py` | [#57181](https://github.com/sgl-project/sglang/pull/57181) |
| ... | 120 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 86
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 87
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-07-20 | [#31681](https://github.com/sgl-project/sglang/pull/31681) | merged | Add Inkling model support | `python/sglang/srt/models/inkling.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py`, `python/sglang/srt/models/inkling_common/kernels/sconv.py` |
| 2026-07-22 | [#32076](https://github.com/sgl-project/sglang/pull/32076) | merged | Fix Inkling kernel imports after migration | `python/sglang/srt/models/inkling_common/kernels/comm.py`, `python/sglang/srt/models/inkling_common/attn.py` |
| 2026-07-27 | [#31840](https://github.com/sgl-project/sglang/pull/31840) | merged | [Inkling] Add minimal DFLASH support | `python/sglang/srt/models/inkling.py` |
| 2026-07-30 | [#32861](https://github.com/sgl-project/sglang/pull/32861) | merged | Fix Inkling tool-call parsing recovery, content handling, and streaming | `python/sglang/srt/function_call/inkling_detector.py` |
| 2026-07-31 | [#33023](https://github.com/sgl-project/sglang/pull/33023) | merged | feat(inkling): migrate short convs onto the ShortConv attention backend | `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`, `python/sglang/srt/models/inkling_common/sconv.py`, `python/sglang/srt/models/inkling_common/kernels/sconv.py` |
| 2026-08-01 | [#33116](https://github.com/sgl-project/sglang/pull/33116) | merged | [Inkling] Hold the short-conv per-step state on one metadata struct | `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`, `python/sglang/srt/models/inkling_common/sconv.py` |
| 2026-08-05 | [#33108](https://github.com/sgl-project/sglang/pull/33108) | merged | feat(dgx-spark): add inkling-small MoE support for sm_121 | `python/sglang/kernels/ops/moe/inkling_moe.py` |
| 2026-08-05 | [#33752](https://github.com/sgl-project/sglang/pull/33752) | merged | [test] Re-enable a pruned Inkling LoRA unit-test set (68 -> 9 cases) | `test/registered/unit/lora/test_inkling_linearized_lora_unit.py` |
| 2026-08-06 | [#33750](https://github.com/sgl-project/sglang/pull/33750) | merged | [Fix] Inkling works with gs:// runai_streamer paths | `python/sglang/srt/models/inkling_common/quantization/config.py` |
| 2026-08-07 | [#33417](https://github.com/sgl-project/sglang/pull/33417) | merged | Fix deterministic inference for Inkling | `python/sglang/srt/models/inkling_common/attn.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py` |
| 2026-08-08 | [#33898](https://github.com/sgl-project/sglang/pull/33898) | merged | [inkling] Render tool-result media instead of coercing content to str | `test/registered/unit/parser/test_inkling_renderer.py`, `python/sglang/srt/parser/inkling_renderer.py` |
| 2026-08-08 | [#33903](https://github.com/sgl-project/sglang/pull/33903) | merged | [Inkling] silu_and_mul: replace helion kernels with plain Triton | `python/sglang/srt/models/inkling_common/moe.py`, `python/sglang/kernels/ops/moe/inkling_moe.py`, `test/registered/kernels/ops/moe/test_inkling_silu_and_mul.py` |
| 2026-08-10 | [#34250](https://github.com/sgl-project/sglang/pull/34250) | merged | Update dspark draft path in Inkling small cookbook | `docs/src/snippets/configs/thinkingmachines/inkling-small.jsx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx` |
| 2026-08-18 | [#35161](https://github.com/sgl-project/sglang/pull/35161) | merged | Skip inkling sheared bias under batch invariance | `python/sglang/srt/models/inkling_common/attn.py` |
| 2026-08-24 | [#35840](https://github.com/sgl-project/sglang/pull/35840) | merged | Add PD test for inkling with mxfp8 KV | `test/registered/disaggregation/test_disaggregation_inkling_mxfp8.py`, `python/sglang/srt/mem_cache/kv_cache_builder.py`, `python/sglang/srt/managers/schedule_batch.py` |
| 2026-09-10 | [#38169](https://github.com/sgl-project/sglang/pull/38169) | merged | [Spec] Stage Inkling MTP draft metadata before verify | `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` |
| 2026-09-22 | [#40725](https://github.com/sgl-project/sglang/pull/40725) | merged | Fix the Inkling per-expert sync test and collect it in the weekly CPU run | `test/registered/unit/models/test_inkling_per_expert_sync.py` |
| 2026-09-28 | [#41144](https://github.com/sgl-project/sglang/pull/41144) | merged | [Unified Memory] Fix Inkling conv-checkpoint track ids written to virtual slot numbers | `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` |
| 2026-10-04 | [#38229](https://github.com/sgl-project/sglang/pull/38229) | merged | fix(inkling): translate unified-memory checkpoint destinations to physical slots | `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`, `python/sglang/srt/models/inkling_common/sconv.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py` |
| 2026-10-10 | [#43447](https://github.com/sgl-project/sglang/pull/43447) | merged | Disable DualGemm fusion for Inkling dense MLP | `python/sglang/srt/models/inkling_common/dense_mlp.py` |
| 2026-10-11 | [#35292](https://github.com/sgl-project/sglang/pull/35292) | merged | fix: default Inkling to fa4 on Hopper | `python/sglang/srt/arg_groups/model_overrides/inkling.py` |
| 2026-10-15 | [#43606](https://github.com/sgl-project/sglang/pull/43606) | merged | [Refactor] inkling: Use short-convolution stage boundaries | `python/sglang/srt/models/inkling.py` |
| 2026-10-17 | [#42288](https://github.com/sgl-project/sglang/pull/42288) | merged | [Refactor] TCPCG: Consolidate attention eager regions and isolate Inkling policy (4/9) | `python/sglang/srt/models/inkling.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py` |
| 2026-10-18 | [#44938](https://github.com/sgl-project/sglang/pull/44938) | merged | [CI] radix-cache: Re-enable Inkling unified cache linker KL test | `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` |
| 2026-10-18 | [#45004](https://github.com/sgl-project/sglang/pull/45004) | merged | [CI] radix-cache: Register the Inkling cache linker KL test to extra-b | `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` |
| 2026-10-20 | [#40899](https://github.com/sgl-project/sglang/pull/40899) | merged | [Fix] inkling: Return 400 instead of 500 for unfetchable/undecodable multimodal input | `test/registered/unit/multimodal/test_inkling_media_errors.py`, `python/sglang/srt/multimodal/inkling/feature_extraction.py`, `python/sglang/srt/multimodal/inkling/image_processing.py` |
| 2026-10-23 | [#45340](https://github.com/sgl-project/sglang/pull/45340) | merged | [Feat] Inkling: render and parse chat via tml-renderers | `test/registered/unit/entrypoints/openai/test_serving_inkling.py`, `python/sglang/srt/entrypoints/openai/serving_inkling.py`, `python/sglang/srt/parser/inkling_tokenizer.py` |
| 2026-10-23 | [#45335](https://github.com/sgl-project/sglang/pull/45335) | merged | [Fix] inkling: Keep BF16 LM-head operands with FP32 output | `test/registered/unit/configs/test_inkling_config.py`, `python/sglang/srt/configs/inkling.py` |
| 2026-11-02 | [#47860](https://github.com/sgl-project/sglang/pull/47860) | merged | [Fix] spec: Give the mocked draft decode backend a cache_loc_dtype in the inkling test | `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` |
| 2026-11-09 | [#46577](https://github.com/sgl-project/sglang/pull/46577) | merged | [Fix] inkling: Skip KV stores for CUDA-graph padding tokens in the fused attn prologue | `test/registered/kernels/ops/attention/test_inkling_attn_prologue_extend_pad.py`, `python/sglang/kernels/jit/csrc/inkling/inkling_attn_prologue_fused.cuh` |
| 2026-11-12 | [#50185](https://github.com/sgl-project/sglang/pull/50185) | merged | [Doc] cookbook: Add Inkling-2-Small deployment recipes | `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-small-benchmarks.jsx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` |
| 2026-11-16 | [#50522](https://github.com/sgl-project/sglang/pull/50522) | merged | [Chore] inkling: Bump tml-renderers to 0.4.1 | `test/registered/unit/entrypoints/openai/test_serving_inkling.py`, `python/sglang/srt/entrypoints/openai/serving_inkling.py`, `test/registered/unit/parser/inkling_tmlv0_golden.json` |
| 2026-11-17 | [#41928](https://github.com/sgl-project/sglang/pull/41928) | merged | [Fix] [AMD] inkling: Initialize Inkling safely on ROCm | `python/sglang/srt/models/inkling_common/attn.py` |
| 2026-11-17 | [#50526](https://github.com/sgl-project/sglang/pull/50526) | merged | [Feat] inkling2: Add all-reduce and exchange kernels | `python/sglang/kernels/ops/communication/inkling2_comm.py`, `python/sglang/kernels/jit/csrc/inkling2/exchange.cuh`, `python/sglang/kernels/jit/csrc/inkling/inkling_all_reduce.cuh` |
| 2026-11-17 | [#50524](https://github.com/sgl-project/sglang/pull/50524) | merged | [Feat] inkling2: Add dense-path kernels | `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py`, `python/sglang/kernels/ops/attention/inkling2_attn_res.py`, `python/sglang/kernels/jit/csrc/inkling2/prologue.cuh` |
| 2026-11-17 | [#50525](https://github.com/sgl-project/sglang/pull/50525) | merged | [Feat] inkling2: Add MoE routing, quantization and grouped GEMM kernels | `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py`, `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh`, `python/sglang/kernels/ops/moe/inkling2_moe.py` |
| 2026-11-17 | [#47293](https://github.com/sgl-project/sglang/pull/47293) | merged | [Fix] unified_cache: Restore Inkling MTP draft state in the direct external linker | `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py`, `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py`, `python/sglang/srt/mem_cache/hicache_auto_size.py` |
| 2026-11-18 | [#51048](https://github.com/sgl-project/sglang/pull/51048) | merged | [Feat] inkling2: Add the FlashInfer CuTe DSL and DeepGEMM MegaMoE kernel ops | `python/sglang/kernels/ops/moe/inkling2_flashinfer_moe.py`, `python/sglang/kernels/ops/moe/inkling2_mega_moe.py`, `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py` |
| 2026-11-19 | [#51231](https://github.com/sgl-project/sglang/pull/51231) | merged | [Chore] inkling: Bump tml-renderers to 0.4.2 | `test/registered/unit/parser/inkling_tmlv0_golden.json`, `python/pyproject.toml` |
| 2026-11-19 | [#51301](https://github.com/sgl-project/sglang/pull/51301) | merged | [Feat] inkling2: Render and parse chat through the inkling2 renderer spec | `python/sglang/srt/entrypoints/openai/serving_inkling.py`, `python/sglang/srt/function_call/inkling2_detector.py`, `test/registered/unit/parser/test_inkling2_renderer.py` |
| 2026-11-19 | [#51302](https://github.com/sgl-project/sglang/pull/51302) | merged | [Feat] inkling2: Add SM90 Marlin, expert and MTP kernel ops | `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py`, `python/sglang/kernels/ops/moe/inkling2_experts_sm90.py`, `python/sglang/kernels/ops/speculative/inkling2_mtp.py` |
| 2026-11-19 | [#50186](https://github.com/sgl-project/sglang/pull/50186) | merged | [Feat] inkling2: Support Inkling-2-Small | `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `test/registered/unit/models/test_inkling2.py`, `python/sglang/srt/models/inkling_common/inkling2_attn.py` |
| 2026-11-20 | [#51552](https://github.com/sgl-project/sglang/pull/51552) | merged | [Test] inkling2: Add a GB300 DSPARK e2e test | `test/registered/e2e/models/test_inkling2_small_gb300.py` |
| 2026-11-20 | [#51595](https://github.com/sgl-project/sglang/pull/51595) | merged | [Perf] inkling2: MegaMoE input for this rank's tokens only | `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `test/registered/unit/models/test_inkling2_moe_kernels.py`, `python/sglang/srt/models/inkling2.py` |
| 2026-11-20 | [#51927](https://github.com/sgl-project/sglang/pull/51927) | merged | [Doc] cookbook: Add Inkling-2-Mini cookbook | `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` |
| 2026-11-20 | [#51930](https://github.com/sgl-project/sglang/pull/51930) | merged | [Doc] cookbook: Point the Inkling-2-Mini install at its pull request | `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` |
| 2026-11-20 | [#51953](https://github.com/sgl-project/sglang/pull/51953) | merged | [Doc] cookbook: Use the rtx6000 hardware id for Inkling-2-Mini | `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx`, `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json` |
| 2026-11-21 | [#52042](https://github.com/sgl-project/sglang/pull/52042) | merged | [Doc] cookbook: Add the Inkling-2 model introductions and hardware tables | `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` |
| 2026-11-25 | [#52726](https://github.com/sgl-project/sglang/pull/52726) | merged | [Feat] [AMD] inkling2: Add the MI35x attention kernels | `python/sglang/kernels/ops/attention/inkling2_attn_hip.py`, `test/registered/kernels/ops/attention/test_inkling2_attn_rocm.py`, `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` |
| 2026-11-25 | [#52727](https://github.com/sgl-project/sglang/pull/52727) | merged | [Feat] [AMD] inkling2: Add the MI35x MoE routing and expert GEMM kernels | `python/sglang/kernels/ops/moe/inkling2_experts_hip.py`, `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py`, `python/sglang/kernels/ops/moe/inkling2_route_hip.py` |
| 2026-11-25 | [#52728](https://github.com/sgl-project/sglang/pull/52728) | merged | [Feat] [AMD] inkling2: Add the MI35x norm, sconv and MTP kernels | `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py`, `test/registered/kernels/ops/speculative/test_inkling2_norm_spec_rocm.py`, `python/sglang/kernels/ops/speculative/inkling2_mtp_hip.py` |
| 2026-11-26 | [#51926](https://github.com/sgl-project/sglang/pull/51926) | merged | [Feat] inkling2: Support Inkling-2-Mini | `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/srt/models/inkling2.py`, `python/sglang/srt/configs/inkling2.py` |
| 2026-11-26 | [#53289](https://github.com/sgl-project/sglang/pull/53289) | merged | [CI] inkling2: Run the vision attention unit test eagerly on aarch64 hosts | `test/registered/unit/models/test_inkling2.py` |
| 2026-11-27 | [#53368](https://github.com/sgl-project/sglang/pull/53368) | merged | [Perf] [NVIDIA] inkling2: SM120 low-M MoE routing and metadata | `test/registered/unit/models/test_inkling2_moe_lowm_sm120.py`, `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/kernels/jit/csrc/inkling2/moe_route_lowm_sm120.cuh` |
| 2026-11-27 | [#53369](https://github.com/sgl-project/sglang/pull/53369) | merged | [Perf] [NVIDIA] inkling2: SM120 low-M MXFP8 MoE grouped GEMM and BF16 combine | `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh`, `python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py` |
| 2026-11-27 | [#53370](https://github.com/sgl-project/sglang/pull/53370) | merged | [Perf] [NVIDIA] inkling2: SM120 low-M NVFP4 MoE grouped GEMM and fused quant | `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/kernels/jit/csrc/inkling2/moe_nvfp4_quant_lowm_sm120.cuh`, `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh` |
| 2026-11-27 | [#53532](https://github.com/sgl-project/sglang/pull/53532) | merged | [Test] inkling2: Add Inkling-2-Mini e2e test | `test/registered/e2e/models/test_inkling2_mini.py` |
| 2026-11-27 | [#53557](https://github.com/sgl-project/sglang/pull/53557) | merged | [Perf] [NVIDIA] inkling2: Gate low-M MXFP8 MoE grouped GEMM on SM121 to T=1 | `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` |
| 2026-11-28 | [#53302](https://github.com/sgl-project/sglang/pull/53302) | merged | [Perf] [NVIDIA] inkling2: Size SM12x SWA decode/verify tiles to fit one SM wave | `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` |
| 2026-11-28 | [#53299](https://github.com/sgl-project/sglang/pull/53299) | merged | [Perf] [NVIDIA] inkling2: Fuse SM120 block attn_res, loop controller, and RMSNorm | `python/sglang/srt/models/inkling2.py`, `python/sglang/kernels/jit/csrc/inkling2/norm_ctrl_sm120.cuh`, `python/sglang/kernels/ops/layernorm/inkling2_norm_ctrl_sm120.py` |
| 2026-11-29 | [#53371](https://github.com/sgl-project/sglang/pull/53371) | merged | [Perf] [NVIDIA] inkling2: Fuse SM120 3-source qkvr BF16 GEMV with PDL | `python/sglang/srt/models/inkling_common/inkling2_attn.py`, `test/registered/unit/models/test_inkling2.py` |
| 2026-11-29 | [#53096](https://github.com/sgl-project/sglang/pull/53096) | merged | [Perf] [NVIDIA] inkling2: Run far keys unmasked and prefetch the bias in Hopper DSpark verify attention | `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py`, `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` |
| 2026-11-29 | [#53891](https://github.com/sgl-project/sglang/pull/53891) | merged | [Fix] tests: Pin Inkling HiCache branching coverage to checkpoint level 3 | `test/registered/e2e/models/test_inkling_small_nvfp4.py` |
| 2026-11-30 | [#50187](https://github.com/sgl-project/sglang/pull/50187) | merged | [Feat] [AMD] model: Add Inkling-2-Small MI35x support | `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py`, `test/registered/unit/models/test_inkling2_rocm.py`, `python/sglang/srt/models/inkling_common/inkling2_attn_hip.py` |
| 2026-11-30 | [#52751](https://github.com/sgl-project/sglang/pull/52751) | merged | [Feat] [AMD] inkling2: Support Inkling-2-Mini on MI35x | `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py`, `python/sglang/srt/models/inkling_common/inkling2_loop.py`, `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py` |
| 2026-12-01 | [#54044](https://github.com/sgl-project/sglang/pull/54044) | merged | [Feat] [AMD] inkling2: Support deterministic inference on MI35x | `python/sglang/srt/models/inkling2.py`, `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py`, `python/sglang/srt/models/inkling_common/inkling2_attn.py` |
| 2026-12-01 | [#53303](https://github.com/sgl-project/sglang/pull/53303) | merged | [Perf] [NVIDIA] inkling2: Fold the MTP Markov bias GEMV into the draft step kernel on SM12x | `python/sglang/srt/models/inkling2_mtp.py` |
| 2026-12-02 | [#53306](https://github.com/sgl-project/sglang/pull/53306) | merged | [Feat] [NVIDIA] inkling2: Serve the MXFP8 KV cache on Hopper | `test/registered/unit/models/test_inkling2_sm90.py`, `test/registered/unit/models/test_inkling2.py`, `python/sglang/srt/models/inkling_common/inkling2_attn.py` |
| 2026-12-02 | [#53301](https://github.com/sgl-project/sglang/pull/53301) | merged | [Perf] [NVIDIA] inkling2: SM120 CUDA MXFP8 verify attention | `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py`, `python/sglang/kernels/jit/csrc/inkling2/rel_verify_mxfp8_sm120.cuh`, `python/sglang/kernels/ops/attention/inkling2_rel_verify_mxfp8_sm120.py` |
| 2026-12-03 | [#53372](https://github.com/sgl-project/sglang/pull/53372) | merged | [Perf] [NVIDIA] inkling2: Source-group qkvr weights to avoid 3x-FLOP prefill | `test/registered/unit/models/test_inkling2.py`, `python/sglang/srt/models/inkling_common/inkling2_attn.py`, `python/sglang/srt/models/inkling2.py` |
| 2026-12-04 | [#55109](https://github.com/sgl-project/sglang/pull/55109) | merged | [Fix] tests: Initialize device capability in the inkling2 anchored attention fixture | `test/registered/unit/models/test_inkling2_attention_kernels.py` |
| 2026-12-04 | [#52630](https://github.com/sgl-project/sglang/pull/52630) | merged | [Perf] kernels: add device::math::rcp_nr_ftz and use in inkling2 routed_quant | `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh` |
| 2026-12-08 | [#51888](https://github.com/sgl-project/sglang/pull/51888) | merged | [Perf] Inkling2: add small tiles for routed NVFP4 GEMMs | `test/registered/unit/models/test_inkling2_moe_kernels.py`, `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py` |
| 2026-12-09 | [#54660](https://github.com/sgl-project/sglang/pull/54660) | merged | [Perf] [NVIDIA] inkling2: Run far keys unmasked and prefetch the bias in Hopper DSpark verify on an MXFP8 KV cache | `test/registered/unit/models/test_inkling2_sm90.py`, `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py`, `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py` |
| 2026-12-11 | [#55606](https://github.com/sgl-project/sglang/pull/55606) | merged | [Perf] [NVIDIA] inkling2: Add SM90 grouped prefill and compact decode MoE kernels | `test/registered/unit/models/test_inkling2_sm90.py`, `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` |
| 2026-12-11 | [#57181](https://github.com/sgl-project/sglang/pull/57181) | merged | [Refactor] inkling: Write and commit verify conv windows at request-unit scratch rows | `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`, `python/sglang/srt/models/inkling_common/attn.py`, `python/sglang/srt/models/inkling_common/sconv.py` |
| 2026-12-12 | [#57461](https://github.com/sgl-project/sglang/pull/57461) | merged | [Doc] [TPU] cookbook: Match the Inkling-2-Small TPU7x recipe to sglang-torchtpu main | `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` |
| 2026-12-14 | [#57882](https://github.com/sgl-project/sglang/pull/57882) | merged | [Test] inkling: Fix the request-unit verify commit test after #57830 | `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` |
| 2026-12-15 | [#54503](https://github.com/sgl-project/sglang/pull/54503) | merged | [Fix] [AMD] inkling2: Allow --dp-size replicas and reject attention data parallelism | `python/sglang/srt/models/inkling2.py`, `python/sglang/srt/arg_groups/model_overrides/inkling.py` |
| 2026-12-16 | [#57624](https://github.com/sgl-project/sglang/pull/57624) | merged | [Test] [NVIDIA] inkling2: Cover the 32-row MXFP8 verify on SM90 and note the WIDE tiles and register cap | `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py`, `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` |
| 2026-12-19 | [#54493](https://github.com/sgl-project/sglang/pull/54493) | merged | [Fix] [AMD] inkling2: Fit the split-K partials' pipeline stages to the device LDS | `test/registered/kernels/ops/gemm/test_inkling2_rocm_lds.py`, `python/sglang/kernels/ops/gemm/inkling2_linear.py` |
| 2026-12-22 | [#60457](https://github.com/sgl-project/sglang/pull/60457) | merged | [Fix] inkling: Fix test_inkling_checkpoint_indices after #56648 | `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` |
| 2026-12-24 | [#58434](https://github.com/sgl-project/sglang/pull/58434) | merged | [Perf] [NVIDIA] inkling2: Reduce controller mix JIT specializations | `python/sglang/kernels/ops/elementwise/inkling2_loop.py`, `test/registered/kernels/ops/elementwise/test_inkling2_loop.py` |
| 2026-12-25 | [#55900](https://github.com/sgl-project/sglang/pull/55900) | merged | [Fix] [AMD] inkling2: Keep router ids in range on non-finite rows | `test/registered/kernels/ops/moe/test_inkling_router_nonfinite.py`, `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py`, `python/sglang/kernels/ops/moe/inkling2_route.py` |
| 2026-12-25 | [#55905](https://github.com/sgl-project/sglang/pull/55905) | merged | [Perf] [AMD] inkling2: single-read attention residual, stacked norm weights read as a view | `test/registered/unit/models/test_inkling2.py`, `python/sglang/srt/models/inkling2.py`, `python/sglang/kernels/ops/layernorm/inkling2_attn_res_1pass_hip.py` |
| 2026-12-25 | [#55907](https://github.com/sgl-project/sglang/pull/55907) | merged | [Perf] [AMD] Inkling-2-Small: tuned BF16 GEMM rows for gfx950 TP8 | `python/sglang/srt/utils/aiter_tuned_configs/bf16/inkling2_small_tp8.csv` |
| 2026-12-25 | [#58804](https://github.com/sgl-project/sglang/pull/58804) | merged | [Perf] [AMD] inkling2: Tune the gfx950 target-verify attention and prologue launches | `test/registered/kernels/ops/attention/test_inkling2_verify_launch.py`, `python/sglang/kernels/ops/attention/inkling2_attn_hip.py`, `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` |

## Per-PR Diff Audit Cards

### PR #31681 - Add Inkling model support

- Link: https://github.com/sgl-project/sglang/pull/31681
- Status/date: merged / 2026-07-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/inkling.py`, `python/sglang/srt/function_call/inkling_detector.py`, `python/sglang/srt/lora/trtllm_lora_temp/inkling_dense.py`, `python/sglang/srt/models/inkling.py`, `python/sglang/srt/models/inkling_common/__init__.py` and 29 files; associated commits `02236fa38cb0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 279 files, +56899/-778, 51462 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling.py` added +1972/-0 (1972 lines); hunks: -0,0 +1,1972; symbols: _shard_full_to_local, _normalize_mm_weight_name, _is_unsupported_mm_weight_name, InklingDecoderLayer, touching `_shard_full_to_local, _normalize_mm_weight_name, _is_unsupported_mm_weight_name`; `python/sglang/srt/models/inkling_common/kernels/comm.py` added +1195/-0 (1195 lines); hunks: -0,0 +1,1195; symbols: _InklingArResources, _ar_jit, _ar_fused_jit, _get_inkling_ar_resources, touching `_InklingArResources, _ar_jit, _ar_fused_jit`; `python/sglang/srt/models/inkling_common/kernels/sconv.py` added +1160/-0 (1160 lines); hunks: -0,0 +1,1160; symbols: SconvDecodeMetadata, SconvExtendMetadata, _conv_prefix_autotune_configs, _causal_conv1d_fwd_with_prefix_kernel, touching `SconvDecodeMetadata, SconvExtendMetadata, _conv_prefix_autotune_configs`; `python/sglang/srt/models/inkling_common/moe.py` added +1098/-0 (1098 lines); hunks: -0,0 +1,1098; symbols: _mm_fp32, _addmm_fp32, _load_gate_weight_padded, inkling_fused_gate_linear_with_fp32_out, touching `_mm_fp32, _addmm_fp32, _load_gate_weight_padded`.
- Code diff details:
  - `python/sglang/srt/models/inkling.py` added +1972/-0 (1972 lines); hunks: -0,0 +1,1972; symbols: _shard_full_to_local, _normalize_mm_weight_name, _is_unsupported_mm_weight_name, InklingDecoderLayer
  - `python/sglang/srt/models/inkling_common/kernels/comm.py` added +1195/-0 (1195 lines); hunks: -0,0 +1,1195; symbols: _InklingArResources, _ar_jit, _ar_fused_jit, _get_inkling_ar_resources
  - `python/sglang/srt/models/inkling_common/kernels/sconv.py` added +1160/-0 (1160 lines); hunks: -0,0 +1,1160; symbols: SconvDecodeMetadata, SconvExtendMetadata, _conv_prefix_autotune_configs, _causal_conv1d_fwd_with_prefix_kernel
  - `python/sglang/srt/models/inkling_common/moe.py` added +1098/-0 (1098 lines); hunks: -0,0 +1,1098; symbols: _mm_fp32, _addmm_fp32, _load_gate_weight_padded, inkling_fused_gate_linear_with_fp32_out
  - `python/sglang/srt/models/inkling_common/sconv.py` added +1047/-0 (1047 lines); hunks: -0,0 +1,1047; symbols: SconvType, ShortConvolution, implements, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling.py
@@ -0,0 +1,1972 @@
+from __future__ import annotations
+import copy
+import logging
+import re
+from typing import Iterable, Optional, Set, Tuple
+import torch
diff -- python/sglang/srt/models/inkling_common/kernels/comm.py
@@ -0,0 +1,1195 @@
+from __future__ import annotations
+import functools
+from typing import TYPE_CHECKING
+import msgspec
+import torch
+from sglang.srt.environ import envs
diff -- python/sglang/srt/models/inkling_common/kernels/sconv.py
@@ -0,0 +1,1160 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling.py` added +1972/-0; `python/sglang/srt/models/inkling_common/kernels/comm.py` added +1195/-0; `python/sglang/srt/models/inkling_common/kernels/sconv.py` added +1160/-0; `python/sglang/srt/models/inkling_common/moe.py` added +1098/-0; `python/sglang/srt/models/inkling_common/sconv.py` added +1047/-0; `python/sglang/srt/models/inkling_common/attn.py` added +978/-0
- Risk and verification: The diff ships test coverage in `python/sglang/jit_kernel/tests/test_moe_preprocess.py`, `python/sglang/jit_kernel/tests/test_sconv_decode_metadata.py`, `python/sglang/jit_kernel/tests/test_sconv_extend_metadata.py`, `python/sglang/test/kits/attention_unittest/runner_modes/cuda_graph_decode_runner.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #32076 - Fix Inkling kernel imports after migration

- Link: https://github.com/sgl-project/sglang/pull/32076
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling_common/attn.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py`; associated commits `b855efd9e66a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +9/-6, 57 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +7/-5 (12 lines); hunks: -94,7 +94,7 @@ def _ar_jit():; -103,7 +103,7 @@ def _ar_jit():; symbols: _ar_jit, _ar_fused_jit, ar_sconv_norm_fusable, all_gather_hidden, touching `_ar_jit, _ar_fused_jit, ar_sconv_norm_fusable`; `python/sglang/srt/models/inkling_common/attn.py` modified +2/-1 (3 lines); hunks: -364,7 +364,8 @@ def _project_qkvr(; symbols: _project_qkvr, _fused_attn_prologue_verify, touching `_project_qkvr, _fused_attn_prologue_verify`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +7/-5 (12 lines); hunks: -94,7 +94,7 @@ def _ar_jit():; -103,7 +103,7 @@ def _ar_jit():; symbols: _ar_jit, _ar_fused_jit, ar_sconv_norm_fusable, all_gather_hidden
  - `python/sglang/srt/models/inkling_common/attn.py` modified +2/-1 (3 lines); hunks: -364,7 +364,8 @@ def _project_qkvr(; symbols: _project_qkvr, _fused_attn_prologue_verify
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/kernels/comm.py
@@ -94,7 +94,7 @@ def _ar_jit():
-    from sglang.jit_kernel import inkling_all_reduce
+    from sglang.kernels.ops.model.inkling import inkling_all_reduce
@@ -103,7 +103,7 @@ def _ar_jit():
-    from sglang.jit_kernel import inkling_ar_fused
+    from sglang.kernels.ops.model.inkling import inkling_ar_fused
@@ -240,7 +240,8 @@ def ar_sconv_norm_fusable(
diff -- python/sglang/srt/models/inkling_common/attn.py
@@ -364,7 +364,8 @@ def _project_qkvr(
-        (jit_kernel/inkling_attn_prologue.py); returns ``(q, k, v, did_store)``.
+        (kernels/ops/model/inkling/inkling_attn_prologue.py); returns
+        ``(q, k, v, did_store)``.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +7/-5; `python/sglang/srt/models/inkling_common/attn.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling_common/attn.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31840 - [Inkling] Add minimal DFLASH support

- Link: https://github.com/sgl-project/sglang/pull/31840
- Status/date: merged / 2026-07-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling.py`; associated commits `1da062f018ff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +186/-26, 355 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling.py` modified +86/-6 (92 lines); hunks: -677,6 +677,32 @@ def get_layer(idx: int, prefix: str) -> InklingDecoderLayer:; -778,6 +804,12 @@ def forward(; symbols: get_layer, set_dflash_layers_to_capture, get_input_embeddings, forward, touching `get_layer, set_dflash_layers_to_capture, get_input_embeddings`.
- Code diff details:
  - `python/sglang/srt/models/inkling.py` modified +86/-6 (92 lines); hunks: -677,6 +677,32 @@ def get_layer(idx: int, prefix: str) -> InklingDecoderLayer:; -778,6 +804,12 @@ def forward(; symbols: get_layer, set_dflash_layers_to_capture, get_input_embeddings, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling.py
@@ -677,6 +677,32 @@ def get_layer(idx: int, prefix: str) -> InklingDecoderLayer:
+        self._dflash_layers_to_capture: set[int] = set()
+    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
+        """Capture post-layer hidden states consumed by a DFLASH drafter."""
+        if layer_ids is None:
+            raise ValueError("DFLASH requires explicit target layer IDs.")
+        if len(layer_ids) != len(set(layer_ids)):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling.py` modified +86/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/speculative_hook.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/models/dflash.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32861 - Fix Inkling tool-call parsing recovery, content handling, and streaming

- Link: https://github.com/sgl-project/sglang/pull/32861
- Status/date: merged / 2026-07-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/inkling_detector.py`; associated commits `07a087bf45f4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +322/-278, 789 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/inkling_detector.py` modified +169/-225 (394 lines); hunks: -1,11 +1,8; -16,9 +13,9; symbols: _reject_nonfinite_number, InklingDetector, __init__, has_tool_call, touching `_reject_nonfinite_number, InklingDetector, __init__`.
- Code diff details:
  - `python/sglang/srt/function_call/inkling_detector.py` modified +169/-225 (394 lines); hunks: -1,11 +1,8; -16,9 +13,9; symbols: _reject_nonfinite_number, InklingDetector, __init__, has_tool_call
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/inkling_detector.py
@@ -1,11 +1,8 @@
-import re
-from partial_json_parser.core.exceptions import MalformedJSON
-from partial_json_parser.core.options import Allow
@@ -16,9 +13,9 @@
-from sglang.srt.function_call.utils import _is_complete_json, _partial_json_loads
+    CONTENT_INVOKE_TOOL_TEXT,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/inkling_detector.py` modified +169/-225
- Risk and verification: The diff ships test coverage in `test/registered/unit/function_call/test_function_call_parser.py`, `test/registered/unit/parser/test_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #33023 - feat(inkling): migrate short convs onto the ShortConv attention backend

- Link: https://github.com/sgl-project/sglang/pull/33023
- Status/date: merged / 2026-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`, `python/sglang/srt/models/inkling.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py`, `python/sglang/srt/models/inkling_common/kernels/sconv.py`, `python/sglang/srt/models/inkling_common/sconv.py`; associated commits `77c77a3da879`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +1197/-437, 1983 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` added +572/-0 (572 lines); hunks: -0,0 +1,572; symbols: InklingShortConvMetadata, InklingShortConvAttnBackend, __init__, _alloc_graph_buffers, touching `InklingShortConvMetadata, InklingShortConvAttnBackend, __init__`; `python/sglang/srt/models/inkling_common/sconv.py` modified +61/-342 (403 lines); hunks: -1,5 +1,4; -10,24 +9,16; symbols: SconvType, ShortConvolution, weight_loader, _owns_extend_metadata, touching `SconvType, ShortConvolution, weight_loader`; `python/sglang/srt/models/inkling_common/kernels/sconv.py` modified +69/-20 (89 lines); hunks: -23,6 +23,49 @@ class SconvExtendMetadata(TypedDict):; -260,23 +303,25 @@ def _fused_decode_metadata_kernel(; symbols: SconvExtendMetadata, SconvMetadataOut, _metadata_out, _fused_decode_metadata_kernel, touching `SconvExtendMetadata, SconvMetadataOut, _metadata_out`; `python/sglang/srt/models/inkling.py` modified +0/-32 (32 lines); hunks: -1198,38 +1198,6 @@ def forward(; symbols: forward, update_conv_state_after_mtp_verify, _load_regular_param, touching `forward, update_conv_state_after_mtp_verify, _load_regular_param`.
- Code diff details:
  - `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` added +572/-0 (572 lines); hunks: -0,0 +1,572; symbols: InklingShortConvMetadata, InklingShortConvAttnBackend, __init__, _alloc_graph_buffers
  - `python/sglang/srt/models/inkling_common/sconv.py` modified +61/-342 (403 lines); hunks: -1,5 +1,4; -10,24 +9,16; symbols: SconvType, ShortConvolution, weight_loader, _owns_extend_metadata
  - `python/sglang/srt/models/inkling_common/kernels/sconv.py` modified +69/-20 (89 lines); hunks: -23,6 +23,49 @@ class SconvExtendMetadata(TypedDict):; -260,23 +303,25 @@ def _fused_decode_metadata_kernel(; symbols: SconvExtendMetadata, SconvMetadataOut, _metadata_out, _fused_decode_metadata_kernel
  - `python/sglang/srt/models/inkling.py` modified +0/-32 (32 lines); hunks: -1198,38 +1198,6 @@ def forward(; symbols: forward, update_conv_state_after_mtp_verify, _load_regular_param
  - `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +1/-1 (2 lines); hunks: -1003,7 +1003,7 @@ def ar_scattered_sconv_fused(; symbols: ar_scattered_sconv_fused
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py
@@ -0,0 +1,572 @@
+# Copyright 2023-2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/models/inkling_common/sconv.py
@@ -1,5 +1,4 @@
-from typing import Any
@@ -10,24 +9,16 @@
-from sglang.srt.model_executor.forward_context import get_req_to_token_pool
+from sglang.srt.model_executor.forward_context import get_attn_backend
-    HIS_ONES,
-    HIS_PREFIX,
diff -- python/sglang/srt/models/inkling_common/kernels/sconv.py
@@ -23,6 +23,49 @@ class SconvExtendMetadata(TypedDict):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` added +572/-0; `python/sglang/srt/models/inkling_common/sconv.py` modified +61/-342; `python/sglang/srt/models/inkling_common/kernels/sconv.py` modified +69/-20; `python/sglang/srt/models/inkling.py` modified +0/-32; `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `test/registered/kernels/ops/mamba/test_sconv_decode_metadata.py`, `test/registered/kernels/ops/mamba/test_sconv_extend_metadata.py`, `test/registered/unit/models/test_inkling_sconv_metadata_once.py`, `test/registered/unit/spec/test_ngram_mamba_verify_update.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #33116 - [Inkling] Hold the short-conv per-step state on one metadata struct

- Link: https://github.com/sgl-project/sglang/pull/33116
- Status/date: merged / 2026-08-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`, `python/sglang/srt/models/inkling_common/sconv.py`; associated commits `934a13ce3e60`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +80/-424, 699 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +47/-37 (84 lines); hunks: -15,7 +15,8; -34,8 +35,9; symbols: InklingShortConvMetadata, InklingShortConvAttnBackend, __init__, touching `InklingShortConvMetadata, InklingShortConvAttnBackend, __init__`; `python/sglang/srt/models/inkling_common/sconv.py` modified +19/-19 (38 lines); hunks: -7,7 +7,6; -123,16 +122,20 @@ def weight_loader(self, param: Parameter, loaded_weight: t...; symbols: weight_loader, _conv_state, _sconv_cache, _intermediate_window, touching `weight_loader, _conv_state, _sconv_cache`.
- Code diff details:
  - `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +47/-37 (84 lines); hunks: -15,7 +15,8; -34,8 +35,9; symbols: InklingShortConvMetadata, InklingShortConvAttnBackend, __init__
  - `python/sglang/srt/models/inkling_common/sconv.py` modified +19/-19 (38 lines); hunks: -7,7 +7,6; -123,16 +122,20 @@ def weight_loader(self, param: Parameter, loaded_weight: t...; symbols: weight_loader, _conv_state, _sconv_cache, _intermediate_window
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py
@@ -15,7 +15,8 @@
-``MambaPool``; the model reaches this via :meth:`conv_state_metadata`, never
+``MambaPool``; the model reaches this via :meth:`conv_state_metadata` for the
+step's metadata and :meth:`sconv_state` for a layer's own conv stream, never
@@ -34,8 +35,9 @@
-from typing import TYPE_CHECKING, Any, NamedTuple, Optional
+from typing import TYPE_CHECKING, Optional
diff -- python/sglang/srt/models/inkling_common/sconv.py
@@ -7,7 +7,6 @@
-from sglang.srt.mem_cache.memory_pool import MambaPool
@@ -123,16 +122,20 @@ def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
-        """This layer's conv-state handle for the current step.
-        ``InklingShortConvAttnBackend`` resolved the whole step-global metadata set
-        once during metadata prep, so this is a pure read shared by every conv
-        module in the step.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +47/-37; `python/sglang/srt/models/inkling_common/sconv.py` modified +19/-19
- Risk and verification: The diff ships test coverage in `test/registered/unit/models/test_inkling_sconv_metadata_once.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #33108 - feat(dgx-spark): add inkling-small MoE support for sm_121

- Link: https://github.com/sgl-project/sglang/pull/33108
- Status/date: merged / 2026-08-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/moe/inkling_moe.py`; associated commits `02cd44c59a69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +52/-1, 82 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/moe/inkling_moe.py` modified +6/-1 (7 lines); hunks: -11,6 +11,7; -884,7 +885,10 @@ def grouped_gemm_triton(; symbols: grouped_gemm_triton, touching `grouped_gemm_triton`.
- Code diff details:
  - `python/sglang/kernels/ops/moe/inkling_moe.py` modified +6/-1 (7 lines); hunks: -11,6 +11,7; -884,7 +885,10 @@ def grouped_gemm_triton(; symbols: grouped_gemm_triton
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/moe/inkling_moe.py
@@ -11,6 +11,7 @@
+from sglang.srt.utils.common import is_sm121
@@ -884,7 +885,10 @@ def grouped_gemm_triton(
-            "num_stages": 4,
+            # sm_121 (GB10 / DGX Spark) caps shared memory at 99 KB per block and
+            # num_stages=4 needs 108 KB. The BLOCK_SIZE_M=128 branch below fits at
+            # its default 3 (96 KB) and needs no gate.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/moe/inkling_moe.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/moe/inkling_moe.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/silu_and_mul_interleaved_sm_121.json`, `python/sglang/srt/utils/common.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33752 - [test] Re-enable a pruned Inkling LoRA unit-test set (68 -> 9 cases)

- Link: https://github.com/sgl-project/sglang/pull/33752
- Status/date: merged / 2026-08-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/lora/test_inkling_linearized_lora_unit.py`; associated commits `b9d572ee0245`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +717/-3162, 4348 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/lora/test_inkling_linearized_lora_unit.py` modified +425/-1089 (1514 lines); hunks: -1,1173 +1,509; symbols: _Flag, __init__, get, is_set, touching `_Flag, __init__, get`.
- Code diff details:
  - `test/registered/unit/lora/test_inkling_linearized_lora_unit.py` modified +425/-1089 (1514 lines); hunks: -1,1173 +1,509; symbols: _Flag, __init__, get, is_set
- Key code excerpts:

```diff
diff -- test/registered/unit/lora/test_inkling_linearized_lora_unit.py
@@ -1,1173 +1,509 @@
-"""Regression tests for Inkling's linearized shared-sink LoRA path.
-The production LoRA module has optional GPU/runtime imports that are unavailable
-in lightweight unit-test environments. The tests compile selected production
-methods directly so every tensor operation remains the real implementation.
-"""
+"""CPU-only regression tests for Inkling's linearized shared-sink LoRA path:
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/lora/test_inkling_linearized_lora_unit.py` modified +425/-1089
- Risk and verification: The diff ships test coverage in `test/registered/unit/lora/test_experimental_sgl_marlin_alignment.py`, `test/registered/unit/lora/test_experimental_sgl_marlin_direct_decode.py`, `test/registered/unit/lora/test_experimental_sgl_marlin_multi_prefill.py`, `test/registered/unit/lora/test_experimental_sgl_marlin_policy.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #33750 - [Fix] Inkling works with gs:// runai_streamer paths

- Link: https://github.com/sgl-project/sglang/pull/33750
- Status/date: merged / 2026-08-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling_common/quantization/config.py`; associated commits `269d51ed4be1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-2, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/quantization/config.py` modified +6/-2 (8 lines); hunks: -18,6 +18,7; -43,10 +44,13 @@ def _get_raw_quant_config(; symbols: _get_raw_quant_config, touching `_get_raw_quant_config`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/quantization/config.py` modified +6/-2 (8 lines); hunks: -18,6 +18,7; -43,10 +44,13 @@ def _get_raw_quant_config(; symbols: _get_raw_quant_config
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/quantization/config.py
@@ -18,6 +18,7 @@
+from sglang.srt.utils.runai_utils import ObjectStorageModel, is_runai_obj_uri
@@ -43,10 +44,13 @@ def _get_raw_quant_config(
-    # A local path holds hf_quant_config.json directly; a remote HF repo id must
-    # first resolve its JSON configs from the hub (mirrors weight_utils.get_quant_config).
+    # A local path holds hf_quant_config.json directly; anything else resolves its
+    # JSON configs first. An object-storage URL is neither a directory nor a valid
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/quantization/config.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling_common/quantization/config.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33417 - Fix deterministic inference for Inkling

- Link: https://github.com/sgl-project/sglang/pull/33417
- Status/date: merged / 2026-08-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling_common/attn.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py`; associated commits `ce84df0fa111`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +590/-5, 733 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/attn.py` modified +11/-3 (14 lines); hunks: -121,7 +121,7 @@ def _rel_proj_kernel_eligible(r: torch.Tensor) -> bool:; -134,7 +134,11 @@ def __init__(self, d_rel: int, rel_extent: int):; symbols: _rel_proj_kernel_eligible, RelLogitsProj, __init__, touching `_rel_proj_kernel_eligible, RelLogitsProj, __init__`; `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +3/-0 (3 lines); hunks: -455,9 +455,12 @@ def symm_mem_all_reduce(; symbols: symm_mem_all_reduce, touching `symm_mem_all_reduce`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/attn.py` modified +11/-3 (14 lines); hunks: -121,7 +121,7 @@ def _rel_proj_kernel_eligible(r: torch.Tensor) -> bool:; -134,7 +134,11 @@ def __init__(self, d_rel: int, rel_extent: int):; symbols: _rel_proj_kernel_eligible, RelLogitsProj, __init__
  - `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +3/-0 (3 lines); hunks: -455,9 +455,12 @@ def symm_mem_all_reduce(; symbols: symm_mem_all_reduce
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/attn.py
@@ -121,7 +121,7 @@ def _rel_proj_kernel_eligible(r: torch.Tensor) -> bool:
-    def __init__(self, d_rel: int, rel_extent: int):
+    def __init__(self, d_rel: int, rel_extent: int, *, deterministic: bool = False):
@@ -134,7 +134,11 @@ def __init__(self, d_rel: int, rel_extent: int):
-        self._proj_dispatch = envs.SGLANG_OPT_USE_INKLING_REL_PROJ_DISPATCH.get()
+        # The dispatch keys off the token count, so a row's kernel would follow
+        # the batch composition.
diff -- python/sglang/srt/models/inkling_common/kernels/comm.py
@@ -455,9 +455,12 @@ def symm_mem_all_reduce(
+        # select_ar_config() keys off the token count; plain multimem below
+        # reduces in a shape-independent order.
+            and not get_exec().deterministic.enable_deterministic_inference
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/attn.py` modified +11/-3; `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +3/-0
- Risk and verification: The diff ships test coverage in `python/sglang/test/cache_consistency_jitter.py`, `test/registered/models_e2e/test_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #33898 - [inkling] Render tool-result media instead of coercing content to str

- Link: https://github.com/sgl-project/sglang/pull/33898
- Status/date: merged / 2026-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/parser/inkling_renderer.py`, `test/registered/unit/parser/test_inkling_renderer.py`; associated commits `c69d59395b6c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +147/-20, 205 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/parser/test_inkling_renderer.py` modified +128/-0 (128 lines); hunks: -3,15 +3,18; -184,6 +187,131 @@ def test_empty_assistant_message_does_not_emit_bare_termin...; symbols: test_empty_assistant_message_does_not_emit_bare_terminator, test_tool_result_renders_image_parts_alongside_text, test_tool_result_placeholder_count_matches_image_parts, test_tool_result_with_multiple_text_blocks_renders_each, touching `test_empty_assistant_message_does_not_emit_bare_terminator, test_tool_result_renders_image_parts_alongside_text, test_tool_result_placeholder_count_matches_image_parts`; `python/sglang/srt/parser/inkling_renderer.py` modified +19/-20 (39 lines); hunks: -99,17 +99,26 @@ def append_effort() -> None:; -249,16 +258,6 @@ def _format_reasoning_effort(reasoning_effort: float) -> str:; symbols: append_effort, _format_reasoning_effort, _expect_string_content, _expect_role, touching `append_effort, _format_reasoning_effort, _expect_string_content`.
- Code diff details:
  - `test/registered/unit/parser/test_inkling_renderer.py` modified +128/-0 (128 lines); hunks: -3,15 +3,18; -184,6 +187,131 @@ def test_empty_assistant_message_does_not_emit_bare_termin...; symbols: test_empty_assistant_message_does_not_emit_bare_terminator, test_tool_result_renders_image_parts_alongside_text, test_tool_result_placeholder_count_matches_image_parts, test_tool_result_with_multiple_text_blocks_renders_each
  - `python/sglang/srt/parser/inkling_renderer.py` modified +19/-20 (39 lines); hunks: -99,17 +99,26 @@ def append_effort() -> None:; -249,16 +258,6 @@ def _format_reasoning_effort(reasoning_effort: float) -> str:; symbols: append_effort, _format_reasoning_effort, _expect_string_content, _expect_role
- Key code excerpts:

```diff
diff -- test/registered/unit/parser/test_inkling_renderer.py
@@ -3,15 +3,18 @@
+    CONTENT_IMAGE,
+    IMAGE_TOKEN_ID,
+    MESSAGE_TOOL,
@@ -184,6 +187,131 @@ def test_empty_assistant_message_does_not_emit_bare_terminator(self):
+    def test_tool_result_renders_image_parts_alongside_text(self):
+        """Bug regression: the tool branch coerced content to a string, so a
diff -- python/sglang/srt/parser/inkling_renderer.py
@@ -99,17 +99,26 @@ def append_effort() -> None:
-            tool_name = message.get("name") or tool_call_id_to_name.get(
-                message.get("tool_call_id") or "", ""
-            )
-            _append_message(
-                input_ids,
-                tokenizer,
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/parser/test_inkling_renderer.py` modified +128/-0
  - runtime: `python/sglang/srt/parser/inkling_renderer.py` modified +19/-20
- Risk and verification: The diff ships test coverage in `test/registered/unit/parser/test_inkling_renderer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #33903 - [Inkling] silu_and_mul: replace helion kernels with plain Triton

- Link: https://github.com/sgl-project/sglang/pull/33903
- Status/date: merged / 2026-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/moe/inkling_moe.py`, `python/sglang/srt/models/inkling_common/moe.py`, `test/registered/kernels/ops/moe/test_inkling_silu_and_mul.py`; associated commits `afb4f37ca509`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +368/-700, 1146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/moe.py` modified +2/-2 (4 lines); hunks: -25,7 +25,7; -572,7 +572,7 @@ def activation(; symbols: activation, touching `activation`; `python/sglang/kernels/ops/moe/inkling_moe.py` modified +207/-123 (330 lines); hunks: -1,163 +1,247; symbols: silu_and_mul_key, silu_and_mul_inputs, _silu_and_mul_helion_interleaved_kernel, silu_and_mul_interleaved_kernel, touching `silu_and_mul_key, silu_and_mul_inputs, _silu_and_mul_helion_interleaved_kernel`; `test/registered/kernels/ops/moe/test_inkling_silu_and_mul.py` added +159/-0 (159 lines); hunks: -0,0 +1,159; symbols: _reference, _ulp_diff_bf16, _check, test_matches_reference, touching `_reference, _ulp_diff_bf16, _check`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/moe.py` modified +2/-2 (4 lines); hunks: -25,7 +25,7; -572,7 +572,7 @@ def activation(; symbols: activation
  - `python/sglang/kernels/ops/moe/inkling_moe.py` modified +207/-123 (330 lines); hunks: -1,163 +1,247; symbols: silu_and_mul_key, silu_and_mul_inputs, _silu_and_mul_helion_interleaved_kernel, silu_and_mul_interleaved_kernel
  - `test/registered/kernels/ops/moe/test_inkling_silu_and_mul.py` added +159/-0 (159 lines); hunks: -0,0 +1,159; symbols: _reference, _ulp_diff_bf16, _check, test_matches_reference
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/moe.py
@@ -25,7 +25,7 @@
-    silu_and_mul_helion,
+    silu_and_mul,
@@ -572,7 +572,7 @@ def activation(
-        return silu_and_mul_helion(
+        return silu_and_mul(
diff -- python/sglang/kernels/ops/moe/inkling_moe.py
@@ -1,163 +1,247 @@
-from functools import partial
-import helion
-import helion.language as hl
-from sglang.srt.layers.moe.moe_runner.triton_utils.helion_utils import (
-    get_model_depths,
-    helion_aot_autotune,
diff -- test/registered/kernels/ops/moe/test_inkling_silu_and_mul.py
@@ -0,0 +1,159 @@
+"""Numerics tests for the plain-Triton silu_and_mul (former helion kernels).
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/moe.py` modified +2/-2; `python/sglang/kernels/ops/moe/inkling_moe.py` modified +207/-123
  - tests: `test/registered/kernels/ops/moe/test_inkling_silu_and_mul.py` added +159/-0
- Risk and verification: The diff ships test coverage in `test/registered/kernels/ops/moe/test_inkling_silu_and_mul.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #34250 - Update dspark draft path in Inkling small cookbook

- Link: https://github.com/sgl-project/sglang/pull/34250
- Status/date: merged / 2026-08-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx`, `docs/src/snippets/configs/thinkingmachines/inkling-small.jsx`; associated commits `430f38ea2530`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +5/-5, 44 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/thinkingmachines/inkling-small.jsx` modified +4/-4 (8 lines); hunks: -751,7 +751,7 @@ export const config = {; -786,7 +786,7 @@ export const config = {; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx` modified +1/-1 (2 lines); hunks: -307,6 +307,6 @@ To try it, select the **Long Context** strategy in the Deplo....
- Code diff details:
  - `docs/src/snippets/configs/thinkingmachines/inkling-small.jsx` modified +4/-4 (8 lines); hunks: -751,7 +751,7 @@ export const config = {; -786,7 +786,7 @@ export const config = {
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx` modified +1/-1 (2 lines); hunks: -307,6 +307,6 @@ To try it, select the **Long Context** strategy in the Deplo...
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/thinkingmachines/inkling-small.jsx
@@ -751,7 +751,7 @@ export const config = {
-        "--speculative-draft-model-path RadixArk/Inkling-Small-DSpark-Preview",
+        "--speculative-draft-model-path RadixArk/Inkling-Small-DSpark",
@@ -786,7 +786,7 @@ export const config = {
-        "--speculative-draft-model-path RadixArk/Inkling-Small-DSpark-Preview",
+        "--speculative-draft-model-path RadixArk/Inkling-Small-DSpark",
@@ -821,7 +821,7 @@ export const config = {
diff -- docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx
@@ -307,6 +307,6 @@ To try it, select the **Long Context** strategy in the Deploy panel above for an
-The **DSpark** deploy strategy is the second speculative-decoding path for Inkling-Small. Unlike **MTP**, which drives Inkling-Small's own multi-layer draft head, DSpark runs a **
+The **DSpark** deploy strategy is the second speculative-decoding path for Inkling-Small. Unlike **MTP**, which drives Inkling-Small's own multi-layer draft head, DSpark runs a **
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/thinkingmachines/inkling-small.jsx` modified +4/-4; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx` modified +1/-1
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx`, `docs/src/snippets/configs/thinkingmachines/inkling-small.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #35161 - Skip inkling sheared bias under batch invariance

- Link: https://github.com/sgl-project/sglang/pull/35161
- Status/date: merged / 2026-08-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling_common/attn.py`; associated commits `d528192bf983`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +20/-17, 65 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/attn.py` modified +12/-1 (13 lines); hunks: -6,6 +6,9; -943,7 +946,15 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/attn.py` modified +12/-1 (13 lines); hunks: -6,6 +6,9; -943,7 +946,15 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/attn.py
@@ -6,6 +6,9 @@
+from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
+    is_batch_invariant,
+)
@@ -943,7 +946,15 @@ def forward(
-        if envs.SGLANG_OPT_USE_INKLING_SHEARED_BIAS.get() and fa4:
+        # The sheared-bias kernel is not batch invariant: its bias tile geometry
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/attn.py` modified +12/-1
- Risk and verification: The diff ships test coverage in `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_hybrid_bitexact.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35840 - Add PD test for inkling with mxfp8 KV

- Link: https://github.com/sgl-project/sglang/pull/35840
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/disaggregation/test_disaggregation_inkling_mxfp8.py`; associated commits `586211bc461c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +260/-13, 346 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/disaggregation/test_disaggregation_inkling_mxfp8.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: TestDisaggregationInklingMXFP8, setUpClass, start_prefill, start_decode, touching `TestDisaggregationInklingMXFP8, setUpClass, start_prefill`; `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +20/-11 (31 lines); hunks: -146,6 +146,18 @@ def _register_legacy_hicache_draft(; -165,8 +177,13 @@ def resolve_decode_retraction_backup(*, tp_worker: BaseTpWo...; symbols: _register_legacy_hicache_draft, uses_ssm_state, resolve_decode_retraction_backup, build_kv_cache, touching `_register_legacy_hicache_draft, uses_ssm_state, resolve_decode_retraction_backup`; `python/sglang/srt/managers/schedule_batch.py` modified +22/-2 (24 lines); hunks: -105,7 +105,7; -1717,15 +1717,30 @@ def reset_for_retract(self):; symbols: reset_for_retract, _mamba_pool_needing_backup, offload_kv_cache, load_kv_cache, touching `reset_for_retract, _mamba_pool_needing_backup, offload_kv_cache`; `python/sglang/srt/mem_cache/memory_pool.py` modified +5/-0 (5 lines); hunks: -1628,6 +1628,9 @@ def item_len_bytes(self, page_size: int) -> int:; -3654,6 +3657,8 @@ def get_kv_size_bytes(self):; symbols: item_len_bytes, KVCache, __init__, get_kv_size_bytes, touching `item_len_bytes, KVCache, __init__`.
- Code diff details:
  - `test/registered/disaggregation/test_disaggregation_inkling_mxfp8.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: TestDisaggregationInklingMXFP8, setUpClass, start_prefill, start_decode
  - `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +20/-11 (31 lines); hunks: -146,6 +146,18 @@ def _register_legacy_hicache_draft(; -165,8 +177,13 @@ def resolve_decode_retraction_backup(*, tp_worker: BaseTpWo...; symbols: _register_legacy_hicache_draft, uses_ssm_state, resolve_decode_retraction_backup, build_kv_cache
  - `python/sglang/srt/managers/schedule_batch.py` modified +22/-2 (24 lines); hunks: -105,7 +105,7; -1717,15 +1717,30 @@ def reset_for_retract(self):; symbols: reset_for_retract, _mamba_pool_needing_backup, offload_kv_cache, load_kv_cache
  - `python/sglang/srt/mem_cache/memory_pool.py` modified +5/-0 (5 lines); hunks: -1628,6 +1628,9 @@ def item_len_bytes(self, page_size: int) -> int:; -3654,6 +3657,8 @@ def get_kv_size_bytes(self):; symbols: item_len_bytes, KVCache, __init__, get_kv_size_bytes
  - `python/sglang/srt/mem_cache/common.py` modified +2/-0 (2 lines); hunks: -35,6 +35,8 @@ class RetractionBackup(NamedTuple):; symbols: RetractionBackup, kv_to_page_indices
- Key code excerpts:

```diff
diff -- test/registered/disaggregation/test_disaggregation_inkling_mxfp8.py
@@ -0,0 +1,132 @@
+"""PD disaggregation for Inkling with MXFP8 KV and a hierarchical prefill cache.
+Inkling ships three heterogeneous state components -- full-attention KV,
+sliding-window KV and ShortConv state -- and MXFP8 adds a block-scale component
+per KV sub-pool, each addressed like the KV it describes. A transfer that drops
+or misaligns any of them collapses generation rather than shaving accuracy.
+MXFP8 KV needs SM100+, so this is Blackwell-only.
diff -- python/sglang/srt/mem_cache/kv_cache_builder.py
@@ -146,6 +146,18 @@ def _register_legacy_hicache_draft(
+def uses_ssm_state(model_config) -> bool:
+    """Whether the model keeps recurrent/conv state alongside its attention KV."""
+    spec = linear_attn_model_spec(model_config)
+    return (
+        hybrid_gdn_config(model_config) is not None
+        or mamba2_config(model_config) is not None
diff -- python/sglang/srt/managers/schedule_batch.py
@@ -105,7 +105,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/disaggregation/test_disaggregation_inkling_mxfp8.py` added +132/-0
  - runtime: `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +20/-11; `python/sglang/srt/managers/schedule_batch.py` modified +22/-2; `python/sglang/srt/mem_cache/memory_pool.py` modified +5/-0; `python/sglang/srt/mem_cache/common.py` modified +2/-0
- Risk and verification: The diff ships test coverage in `test/registered/disaggregation/test_disaggregation_inkling_mxfp8.py`, `test/registered/unit/mem_cache/test_retraction_mamba_backup.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38169 - [Spec] Stage Inkling MTP draft metadata before verify

- Link: https://github.com/sgl-project/sglang/pull/38169
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`; associated commits `bb15be6d79d3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +205/-35, 395 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +54/-8 (62 lines); hunks: -501,16 +501,22 @@ def commit_conv_state_after_mtp_verify(; -548,6 +554,43 @@ class InklingShortConvHybridAttnBackend(ShortConvHybridAttn...; symbols: commit_conv_state_after_mtp_verify, InklingShortConvHybridAttnBackend, supports_draft_extend_metadata_staging, init_forward_metadata_out_graph, touching `commit_conv_state_after_mtp_verify, InklingShortConvHybridAttnBackend, supports_draft_extend_metadata_staging`.
- Code diff details:
  - `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +54/-8 (62 lines); hunks: -501,16 +501,22 @@ def commit_conv_state_after_mtp_verify(; -548,6 +554,43 @@ class InklingShortConvHybridAttnBackend(ShortConvHybridAttn...; symbols: commit_conv_state_after_mtp_verify, InklingShortConvHybridAttnBackend, supports_draft_extend_metadata_staging, init_forward_metadata_out_graph
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py
@@ -501,16 +501,22 @@ def commit_conv_state_after_mtp_verify(
-        """Commit the TARGET_VERIFY conv windows at each request's last accepted step.
-        Slot ids come from ``req_pool_indices``, not the per-step
-        ``self._cache_indices``: this runs after the forward context exits, so that
-        buffer may already belong to a later forward.
-        """
+        """Commit the TARGET_VERIFY conv windows at each request's last accepted step."""
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +54/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/base_attn_backend.py`, `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40725 - Fix the Inkling per-expert sync test and collect it in the weekly CPU run

- Link: https://github.com/sgl-project/sglang/pull/40725
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/models/test_inkling_per_expert_sync.py`; associated commits `db73f35f4a52`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +21/-20, 75 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_inkling_per_expert_sync.py` renamed +21/-20 (41 lines); hunks: -1,7 +1,7; -11,7 +11,7; symbols: _expected_stacks, TestPerExpertSync, setUp, tearDown, touching `_expected_stacks, TestPerExpertSync, setUp`.
- Code diff details:
  - `test/registered/unit/models/test_inkling_per_expert_sync.py` renamed +21/-20 (41 lines); hunks: -1,7 +1,7; -11,7 +11,7; symbols: _expected_stacks, TestPerExpertSync, setUp, tearDown
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_inkling_per_expert_sync.py
@@ -1,7 +1,7 @@
-Exercises ``_load_per_expert_param`` on a simulated EP x MoE-TP grid (parallel
-helpers monkeypatched, no process groups) and checks every (ep_rank, tp_rank)
+Exercises ``_load_per_expert_param`` on a simulated EP x MoE-TP grid (topology
+published on the runtime context, no process groups) and checks every (ep_rank, tp_rank)
@@ -11,7 +11,7 @@
-Run: python3 test/srt/models/test_inkling_per_expert_sync.py
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_inkling_per_expert_sync.py` renamed +21/-20
- Risk and verification: The diff ships test coverage in `test/registered/unit/models/test_inkling_per_expert_sync.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41144 - [Unified Memory] Fix Inkling conv-checkpoint track ids written to virtual slot numbers

- Link: https://github.com/sgl-project/sglang/pull/41144
- Status/date: merged / 2026-09-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`; associated commits `da3eb6db32a1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +47/-1, 83 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +18/-0 (18 lines); hunks: -155,6 +155,8 @@ def _alloc_graph_buffers(self):; -269,6 +271,22 @@ def _prepare_slot_indices(self, forward_batch: ForwardBatch):; symbols: _alloc_graph_buffers, _prepare_slot_indices, _translate_track_indices, _refresh_sconv_metadata, touching `_alloc_graph_buffers, _prepare_slot_indices, _translate_track_indices`.
- Code diff details:
  - `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +18/-0 (18 lines); hunks: -155,6 +155,8 @@ def _alloc_graph_buffers(self):; -269,6 +271,22 @@ def _prepare_slot_indices(self, forward_batch: ForwardBatch):; symbols: _alloc_graph_buffers, _prepare_slot_indices, _translate_track_indices, _refresh_sconv_metadata
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py
@@ -155,6 +155,8 @@ def _alloc_graph_buffers(self):
+        # Graph-static: captured track scatters read this address.
+        self._track_indices_buf = torch.zeros(max_bs, dtype=torch.int64, device=dev)
@@ -269,6 +271,22 @@ def _prepare_slot_indices(self, forward_batch: ForwardBatch):
+        if not self._slot_gather_recordable:
+            self._translate_track_indices(forward_batch)
+    def _translate_track_indices(self, forward_batch: ForwardBatch):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +18/-0
- Risk and verification: The diff ships test coverage in `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_hybrid_bitexact.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38229 - fix(inkling): translate unified-memory checkpoint destinations to physical slots

- Link: https://github.com/sgl-project/sglang/pull/38229
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py`, `python/sglang/srt/models/inkling_common/attn.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py`, `python/sglang/srt/models/inkling_common/sconv.py`, `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py`; associated commits `1d02a36bb7ec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1099/-24, 1330 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +32/-17 (49 lines); hunks: -85,6 +85,8 @@ class InklingShortConvMetadata(msgspec.Struct):; -144,7 +146,10 @@ def _alloc_graph_buffers(self):; symbols: InklingShortConvMetadata, InklingShortConvAttnBackend, _alloc_graph_buffers, init_forward_metadata_capture_cpu_graph, touching `InklingShortConvMetadata, InklingShortConvAttnBackend, _alloc_graph_buffers`; `python/sglang/srt/models/inkling_common/sconv.py` modified +4/-4 (8 lines); hunks: -198,7 +198,7 @@ def _apply_decode_sconv_kernel(; -216,7 +216,7 @@ def _prepare_extend_sconv_cache(; symbols: _apply_decode_sconv_kernel, _prepare_extend_sconv_cache, _save_intermediate_conv_windows, _update_sconv_cache_for_draft_extend, touching `_apply_decode_sconv_kernel, _prepare_extend_sconv_cache, _save_intermediate_conv_windows`; `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +2/-2 (4 lines); hunks: -359,7 +359,7 @@ def ar_sconv_norm_fused(; -834,7 +834,7 @@ def ar_scattered_sconv_fused(; symbols: ar_sconv_norm_fused, ar_scattered_sconv_fused, touching `ar_sconv_norm_fused, ar_scattered_sconv_fused`; `python/sglang/srt/models/inkling_common/attn.py` modified +1/-1 (2 lines); hunks: -725,7 +725,7 @@ def _fused_attn_prologue_decode(self, q, k, v, forward_batch...; symbols: _fused_attn_prologue_decode, touching `_fused_attn_prologue_decode`.
- Code diff details:
  - `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +32/-17 (49 lines); hunks: -85,6 +85,8 @@ class InklingShortConvMetadata(msgspec.Struct):; -144,7 +146,10 @@ def _alloc_graph_buffers(self):; symbols: InklingShortConvMetadata, InklingShortConvAttnBackend, _alloc_graph_buffers, init_forward_metadata_capture_cpu_graph
  - `python/sglang/srt/models/inkling_common/sconv.py` modified +4/-4 (8 lines); hunks: -198,7 +198,7 @@ def _apply_decode_sconv_kernel(; -216,7 +216,7 @@ def _prepare_extend_sconv_cache(; symbols: _apply_decode_sconv_kernel, _prepare_extend_sconv_cache, _save_intermediate_conv_windows, _update_sconv_cache_for_draft_extend
  - `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +2/-2 (4 lines); hunks: -359,7 +359,7 @@ def ar_sconv_norm_fused(; -834,7 +834,7 @@ def ar_scattered_sconv_fused(; symbols: ar_sconv_norm_fused, ar_scattered_sconv_fused
  - `python/sglang/srt/models/inkling_common/attn.py` modified +1/-1 (2 lines); hunks: -725,7 +725,7 @@ def _fused_attn_prologue_decode(self, q, k, v, forward_batch...; symbols: _fused_attn_prologue_decode
  - `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` added +997/-0 (997 lines); hunks: -0,0 +1,997; symbols: TestInklingCheckpointIndices, make_backend, batch, scatter
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py
@@ -85,6 +85,8 @@ class InklingShortConvMetadata(msgspec.Struct):
+    # Kernel-facing checkpoint slots. ForwardBatch retains the virtual source.
+    track_cache_indices: Optional[torch.Tensor] = None
@@ -144,7 +146,10 @@ def _alloc_graph_buffers(self):
-        # Inert track fields for graph capture: a capture warmup batch that
+        # Prefill can capture before init_cuda_graph_state. Keep the translated
+        # checkpoint destinations at one address across both graph phases.
diff -- python/sglang/srt/models/inkling_common/sconv.py
@@ -198,7 +198,7 @@ def _apply_decode_sconv_kernel(
-            track_indices=forward_batch.mamba_track_indices,
+            track_indices=self._conv_state(forward_batch).track_cache_indices,
@@ -216,7 +216,7 @@ def _prepare_extend_sconv_cache(
-                dst_indices=forward_batch.mamba_track_indices,
+                dst_indices=self._conv_state(forward_batch).track_cache_indices,
@@ -269,7 +269,7 @@ def _update_sconv_cache_for_draft_extend(
diff -- python/sglang/srt/models/inkling_common/kernels/comm.py
@@ -359,7 +359,7 @@ def ar_sconv_norm_fused(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +32/-17; `python/sglang/srt/models/inkling_common/sconv.py` modified +4/-4; `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +2/-2; `python/sglang/srt/models/inkling_common/attn.py` modified +1/-1
  - tests: `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` added +997/-0
- Risk and verification: The diff ships test coverage in `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #43447 - Disable DualGemm fusion for Inkling dense MLP

- Link: https://github.com/sgl-project/sglang/pull/43447
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling_common/dense_mlp.py`; associated commits `9b37e28b83bb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-0, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/dense_mlp.py` modified +2/-0 (2 lines); hunks: -120,6 +120,8 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/dense_mlp.py` modified +2/-0 (2 lines); hunks: -120,6 +120,8 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/dense_mlp.py
@@ -120,6 +120,8 @@ def __init__(
+        # DualGemm assumes [gate||up] and SiluAndMul; it would bypass act_fn.
+        self.dual_gemm.mode = None
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/dense_mlp.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling_common/dense_mlp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35292 - fix: default Inkling to fa4 on Hopper

- Link: https://github.com/sgl-project/sglang/pull/35292
- Status/date: merged / 2026-10-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/inkling.py`; associated commits `d26b6a5a9c47`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +5/-2, 21 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/inkling.py` modified +5/-2 (7 lines); hunks: -58,15 +58,18 @@ def _inkling_overrides(server_args: Any, hf_config: Any) ->...; symbols: _inkling_overrides, touching `_inkling_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/inkling.py` modified +5/-2 (7 lines); hunks: -58,15 +58,18 @@ def _inkling_overrides(server_args: Any, hf_config: Any) ->...; symbols: _inkling_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/inkling.py
@@ -58,15 +58,18 @@ def _inkling_overrides(server_args: Any, hf_config: Any) -> dict:
-    # Inkling attention runs only on the fa4 (Blackwell) or triton backends --
+    # Inkling attention runs only on the fa4 (Hopper/Blackwell) or triton backends --
-        inkling_attn_backend = "fa4" if get_platform().is_sm100 else "triton"
+        if get_platform().is_sm90 or get_platform().is_sm100:
+            inkling_attn_backend = "fa4"
+        else:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/inkling.py` modified +5/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/inkling.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43606 - [Refactor] inkling: Use short-convolution stage boundaries

- Link: https://github.com/sgl-project/sglang/pull/43606
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling.py`; associated commits `3a835cf417d5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +1347/-523, 2407 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling.py` modified +441/-510 (951 lines); hunks: -4,6 +4,7; -17,6 +18,29; symbols: _is_unsupported_mm_weight_name, _merge_tp1_shared, _inkling_sum, _inkling_fusable, touching `_is_unsupported_mm_weight_name, _merge_tp1_shared, _inkling_sum`.
- Code diff details:
  - `python/sglang/srt/models/inkling.py` modified +441/-510 (951 lines); hunks: -4,6 +4,7; -17,6 +18,29; symbols: _is_unsupported_mm_weight_name, _merge_tp1_shared, _inkling_sum, _inkling_fusable
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling.py
@@ -4,6 +4,7 @@
+from functools import partial
@@ -17,6 +18,29 @@
+from sglang.srt.layers.layer_boundary import (
+    ReadoutFusion,
+    append_stages,
+    declare_attn,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling.py` modified +441/-510
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42288 - [Refactor] TCPCG: Consolidate attention eager regions and isolate Inkling policy (4/9)

- Link: https://github.com/sgl-project/sglang/pull/42288
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py`; associated commits `b234b5c32e0d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +1320/-1662, 3629 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling.py` modified +29/-16 (45 lines); hunks: -4,6 +4,7; -45,7 +46,6; symbols: _is_unsupported_mm_weight_name, force_eager_attention, _merge_tp1_shared, can_fuse, touching `_is_unsupported_mm_weight_name, force_eager_attention, _merge_tp1_shared`; `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +16/-15 (31 lines); hunks: -7,6 +7,12; -710,23 +716,22 @@ def scattered_ar_sconv_fusable(; symbols: scattered_ar_sconv_fusable, fullwidth_ar_sconv_fusable, touching `scattered_ar_sconv_fusable, fullwidth_ar_sconv_fusable`.
- Code diff details:
  - `python/sglang/srt/models/inkling.py` modified +29/-16 (45 lines); hunks: -4,6 +4,7; -45,7 +46,6; symbols: _is_unsupported_mm_weight_name, force_eager_attention, _merge_tp1_shared, can_fuse
  - `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +16/-15 (31 lines); hunks: -7,6 +7,12; -710,23 +716,22 @@ def scattered_ar_sconv_fusable(; symbols: scattered_ar_sconv_fusable, fullwidth_ar_sconv_fusable
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling.py
@@ -4,6 +4,7 @@
+from contextlib import contextmanager
@@ -45,7 +46,6 @@
-from sglang.srt.layers.radix_attention import force_eager_attention
@@ -65,8 +65,9 @@
-from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
-    get_tc_piecewise_forward_context,
diff -- python/sglang/srt/models/inkling_common/kernels/comm.py
@@ -7,6 +7,12 @@
+from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
+    is_in_breakable_cuda_graph,
+)
+from sglang.srt.model_executor.runner_utils.prefill_graph import (
+    is_in_prefill_graph_scope,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling.py` modified +29/-16; `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +16/-15
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling.py`, `python/sglang/srt/models/inkling_common/kernels/comm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44938 - [CI] radix-cache: Re-enable Inkling unified cache linker KL test

- Link: https://github.com/sgl-project/sglang/pull/44938
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py`; associated commits `f8e32706fc2f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-2, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` modified +2/-2 (4 lines); hunks: -26,8 +26,8.
- Code diff details:
  - `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` modified +2/-2 (4 lines); hunks: -26,8 +26,8
- Key code excerpts:

```diff
diff -- test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py
@@ -26,8 +26,8 @@
-    runner_config="1-gpu-large",
-    disabled="Re-enable after #44220 merges: Full prefill graph must wait for layer-wise loads; until 2026-10-29",
+    # Direct GPU transfers require an RDMA-capable runner, even for TP=1.
+    runner_config="4-gpu-h100",
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45004 - [CI] radix-cache: Register the Inkling cache linker KL test to extra-b

- Link: https://github.com/sgl-project/sglang/pull/45004
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py`; associated commits `d4e3c163c95a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7.
- Code diff details:
  - `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7
- Key code excerpts:

```diff
diff -- test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py
@@ -25,7 +25,7 @@
-    stage="extra-a",
+    stage="extra-b",
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #40899 - [Fix] inkling: Return 400 instead of 500 for unfetchable/undecodable multimodal input

- Link: https://github.com/sgl-project/sglang/pull/40899
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/inkling/feature_extraction.py`, `python/sglang/srt/multimodal/inkling/image_processing.py`, `python/sglang/srt/multimodal/inkling/image_processing_rust.py`, `python/sglang/srt/multimodal/processors/inkling.py`, `test/registered/unit/multimodal/test_inkling_media_errors.py`; associated commits `71ee2dc95021`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +369/-15, 462 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/multimodal/test_inkling_media_errors.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: _session_raising, _png_bytes, _broken_chunk_png_bytes, TestResolveMediaItemIsClientError, touching `_session_raising, _png_bytes, _broken_chunk_png_bytes`; `python/sglang/srt/multimodal/inkling/feature_extraction.py` modified +24/-5 (29 lines); hunks: -2,6 +2,7; -29,6 +30,10 @@ class InklingAudioEncoderParams:; symbols: InklingAudioEncoderParams, _load_audio_bytes, _to_exact_int, _decode_audio, touching `InklingAudioEncoderParams, _load_audio_bytes, _to_exact_int`; `python/sglang/srt/multimodal/inkling/image_processing.py` modified +21/-3 (24 lines); hunks: -2,6 +2,7; -17,6 +18,9; symbols: _validate_image_rescale, _load_image_bytes, _encode_image_bytes, touching `_validate_image_rescale, _load_image_bytes, _encode_image_bytes`; `python/sglang/srt/multimodal/processors/inkling.py` modified +16/-6 (22 lines); hunks: -52,7 +52,7; -78,11 +78,21 @@ def _resolve_media_item(item):; symbols: _resolve_media_item, touching `_resolve_media_item`.
- Code diff details:
  - `test/registered/unit/multimodal/test_inkling_media_errors.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: _session_raising, _png_bytes, _broken_chunk_png_bytes, TestResolveMediaItemIsClientError
  - `python/sglang/srt/multimodal/inkling/feature_extraction.py` modified +24/-5 (29 lines); hunks: -2,6 +2,7; -29,6 +30,10 @@ class InklingAudioEncoderParams:; symbols: InklingAudioEncoderParams, _load_audio_bytes, _to_exact_int, _decode_audio
  - `python/sglang/srt/multimodal/inkling/image_processing.py` modified +21/-3 (24 lines); hunks: -2,6 +2,7; -17,6 +18,9; symbols: _validate_image_rescale, _load_image_bytes, _encode_image_bytes
  - `python/sglang/srt/multimodal/processors/inkling.py` modified +16/-6 (22 lines); hunks: -52,7 +52,7; -78,11 +78,21 @@ def _resolve_media_item(item):; symbols: _resolve_media_item
  - `python/sglang/srt/multimodal/inkling/image_processing_rust.py` modified +5/-1 (6 lines); hunks: -34,7 +34,11 @@ def _bits_to_bthwc(; symbols: _bits_to_bthwc, _pil_decode, InklingRustImageProcessor
- Key code excerpts:

```diff
diff -- test/registered/unit/multimodal/test_inkling_media_errors.py
@@ -0,0 +1,303 @@
+"""Unit tests for client-error classification in Inkling's multimodal fetch/decode path."""
+from sglang.test.ci.ci_register import register_cpu_ci
+register_cpu_ci(est_time=8, suite="base-a-test-cpu")
+import errno
+import io
+import tempfile
diff -- python/sglang/srt/multimodal/inkling/feature_extraction.py
@@ -2,6 +2,7 @@
+import errno
@@ -29,6 +30,10 @@ class InklingAudioEncoderParams:
+# Anything else (EMFILE, ENOSPC, EACCES, ...) is a server-side fault, not a bad path.
+_EXPECTED_PATH_ERRNOS = {errno.ENOENT, errno.ENOTDIR, errno.EISDIR, errno.ENAMETOOLONG}
@@ -41,8 +46,19 @@ def _load_audio_bytes(audio) -> bytes:
-        with open(path, "rb") as f:
diff -- python/sglang/srt/multimodal/inkling/image_processing.py
@@ -2,6 +2,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/multimodal/test_inkling_media_errors.py` added +303/-0
  - runtime: `python/sglang/srt/multimodal/inkling/feature_extraction.py` modified +24/-5; `python/sglang/srt/multimodal/inkling/image_processing.py` modified +21/-3; `python/sglang/srt/multimodal/processors/inkling.py` modified +16/-6; `python/sglang/srt/multimodal/inkling/image_processing_rust.py` modified +5/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/multimodal/test_inkling_media_errors.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45340 - [Feat] Inkling: render and parse chat via tml-renderers

- Link: https://github.com/sgl-project/sglang/pull/45340
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/entrypoints/openai/serving_inkling.py`, `python/sglang/srt/parser/inkling_output.py`, `python/sglang/srt/parser/inkling_renderer.py`, `python/sglang/srt/parser/inkling_tokenizer.py`, `test/manual/parser/gen_inkling_tmlv0_golden.py` and 7 files; associated commits `8b9f72417fa8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +3139/-960, 4338 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/entrypoints/openai/test_serving_inkling.py` added +657/-0 (657 lines); hunks: -0,0 +1,657; symbols: _inkling_serving, InklingReasoningEffortTest, test_parse_reasoning_effort, test_env_default, touching `_inkling_serving, InklingReasoningEffortTest, test_parse_reasoning_effort`; `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +366/-43 (409 lines); hunks: -1,67 +1,390; symbols: InklingChatEncodingAdapter, __init__, output, encode_messages, touching `InklingChatEncodingAdapter, __init__, output`; `python/sglang/srt/parser/inkling_tokenizer.py` modified +0/-51 (51 lines); hunks: -1,9 +1,5; -56,50 +52,3; symbols: normalize_special_token, InklingTokenizer, encode_text, encode_special, touching `normalize_special_token, InklingTokenizer, encode_text`; `test/registered/unit/parser/test_inkling_renderer.py` modified +269/-322 (591 lines); hunks: -1,369 +1,316; symbols: _text, _InklingTokenizer, encode_special, encode_text, touching `_text, _InklingTokenizer, encode_special`.
- Code diff details:
  - `test/registered/unit/entrypoints/openai/test_serving_inkling.py` added +657/-0 (657 lines); hunks: -0,0 +1,657; symbols: _inkling_serving, InklingReasoningEffortTest, test_parse_reasoning_effort, test_env_default
  - `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +366/-43 (409 lines); hunks: -1,67 +1,390; symbols: InklingChatEncodingAdapter, __init__, output, encode_messages
  - `python/sglang/srt/parser/inkling_tokenizer.py` modified +0/-51 (51 lines); hunks: -1,9 +1,5; -56,50 +52,3; symbols: normalize_special_token, InklingTokenizer, encode_text, encode_special
  - `test/registered/unit/parser/test_inkling_renderer.py` modified +269/-322 (591 lines); hunks: -1,369 +1,316; symbols: _text, _InklingTokenizer, encode_special, encode_text
  - `test/registered/unit/parser/inkling_tmlv0_golden.json` added +531/-0 (531 lines); hunks: -0,0 +1,531
- Key code excerpts:

```diff
diff -- test/registered/unit/entrypoints/openai/test_serving_inkling.py
@@ -0,0 +1,657 @@
+from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel
+maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel
+import json
+import unittest
+from types import SimpleNamespace
+from unittest.mock import Mock
diff -- python/sglang/srt/entrypoints/openai/serving_inkling.py
@@ -1,67 +1,390 @@
+"""Inkling serving glue: prompt rendering and token-level output parsing for the
+Chat Completions and Responses APIs."""
+import math
-from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
+from sglang.srt.entrypoints.openai.protocol import (
+    ChatCompletionRequest,
diff -- python/sglang/srt/parser/inkling_tokenizer.py
@@ -1,9 +1,5 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/entrypoints/openai/test_serving_inkling.py` added +657/-0; `test/registered/unit/parser/test_inkling_renderer.py` modified +269/-322; `test/registered/unit/parser/inkling_tmlv0_golden.json` added +531/-0; `test/manual/parser/gen_inkling_tmlv0_golden.py` added +446/-0
  - runtime: `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +366/-43; `python/sglang/srt/parser/inkling_tokenizer.py` modified +0/-51; `python/sglang/srt/parser/inkling_renderer.py` modified +192/-282; `python/sglang/srt/parser/inkling_output.py` added +312/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/entrypoints/openai/test_serving_inkling.py`, `test/registered/unit/parser/test_inkling_renderer.py`, `test/registered/unit/parser/inkling_tmlv0_golden.json`, `test/manual/parser/gen_inkling_tmlv0_golden.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45335 - [Fix] inkling: Keep BF16 LM-head operands with FP32 output

- Link: https://github.com/sgl-project/sglang/pull/45335
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/inkling.py`, `test/registered/unit/configs/test_inkling_config.py`; associated commits `855c092deb93`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +128/-1, 159 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/configs/test_inkling_config.py` added +60/-0 (60 lines); hunks: -0,0 +1,60; symbols: TestInklingHeadPrecision, setUp, _logits, test_output_only_default_keeps_cpu_projection_bf16, touching `TestInklingHeadPrecision, setUp, _logits`; `python/sglang/srt/configs/inkling.py` modified +3/-0 (3 lines); hunks: -68,6 +68,7 @@ def __init__(; -184,6 +185,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `test/registered/unit/configs/test_inkling_config.py` added +60/-0 (60 lines); hunks: -0,0 +1,60; symbols: TestInklingHeadPrecision, setUp, _logits, test_output_only_default_keeps_cpu_projection_bf16
  - `python/sglang/srt/configs/inkling.py` modified +3/-0 (3 lines); hunks: -68,6 +68,7 @@ def __init__(; -184,6 +185,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- test/registered/unit/configs/test_inkling_config.py
@@ -0,0 +1,60 @@
+"""Output-only precision must not promote CPU head operands to FP32."""
+import unittest
+import torch
+from torch import nn
+from sglang.srt.configs.inkling import InklingModelConfig
+from sglang.srt.layers.logits_processor import LogitsProcessor
diff -- python/sglang/srt/configs/inkling.py
@@ -68,6 +68,7 @@ def __init__(
+        enable_lm_head_output_fp32: bool = True,
@@ -184,6 +185,8 @@ def __init__(
+        # Preserve CUDA projection scores without promoting the inputs or weights.
+        self.enable_lm_head_output_fp32 = enable_lm_head_output_fp32
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/configs/test_inkling_config.py` added +60/-0
  - runtime: `python/sglang/srt/configs/inkling.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/configs/test_inkling_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #47860 - [Fix] spec: Give the mocked draft decode backend a cache_loc_dtype in the inkling test

- Link: https://github.com/sgl-project/sglang/pull/47860
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py`; associated commits `c0c7af402b49`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` modified +1/-1 (2 lines); hunks: -748,7 +748,7 @@ def _allocate_production_draft_buffers(self, multilayer, tra...; symbols: _allocate_production_draft_buffers, touching `_allocate_production_draft_buffers`.
- Code diff details:
  - `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` modified +1/-1 (2 lines); hunks: -748,7 +748,7 @@ def _allocate_production_draft_buffers(self, multilayer, tra...; symbols: _allocate_production_draft_buffers
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py
@@ -748,7 +748,7 @@ def _allocate_production_draft_buffers(self, multilayer, tracking):
-                "resolve_decode_backend": Mock(),
+                "resolve_decode_backend": Mock(cache_loc_dtype=torch.int64),
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #46577 - [Fix] inkling: Skip KV stores for CUDA-graph padding tokens in the fused attn prologue

- Link: https://github.com/sgl-project/sglang/pull/46577
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling/inkling_attn_prologue_fused.cuh`, `test/registered/kernels/ops/attention/test_inkling_attn_prologue_extend_pad.py`; associated commits `397254e90219`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +120/-1, 143 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/attention/test_inkling_attn_prologue_extend_pad.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: test_extend_prologue_skips_padded_tokens, touching `test_extend_prologue_skips_padded_tokens`; `python/sglang/kernels/jit/csrc/inkling/inkling_attn_prologue_fused.cuh` modified +5/-1 (6 lines); hunks: -966,6 +966,7 @@ struct AttnPrologueExtendParams {; -1151,7 +1152,9 @@ __global__ __launch_bounds__(1024, 1) void inkling_attn_pr....
- Code diff details:
  - `test/registered/kernels/ops/attention/test_inkling_attn_prologue_extend_pad.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: test_extend_prologue_skips_padded_tokens
  - `python/sglang/kernels/jit/csrc/inkling/inkling_attn_prologue_fused.cuh` modified +5/-1 (6 lines); hunks: -966,6 +966,7 @@ struct AttnPrologueExtendParams {; -1151,7 +1152,9 @@ __global__ __launch_bounds__(1024, 1) void inkling_attn_pr...
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/attention/test_inkling_attn_prologue_extend_pad.py
@@ -0,0 +1,115 @@
+"""The fused attn prologue extend kernel must not store K/V for the padded tail
+of a CUDA-graph launch (tokens at or beyond cu[B]); real tokens are still stored.
+"""
+import sys
+import pytest
+import torch
diff -- python/sglang/kernels/jit/csrc/inkling/inkling_attn_prologue_fused.cuh
@@ -966,6 +966,7 @@ struct AttnPrologueExtendParams {
+  uint32_t B;  // real sequences; cu[B] = real tokens
@@ -1151,7 +1152,9 @@ __global__ __launch_bounds__(1024, 1) void inkling_attn_prologue_extend_kernel(
-    if (kv_slot >= 0) {  // SWA full->swa translation can yield -1 sentinels
+    // Graph padding tokens (t >= cu[B]) map to slot 0; do not store them.
+    const bool is_real_token = static_cast<int64_t>(t) < static_cast<const int64_t*>(p.cu)[p.B];
+    if (kv_slot >= 0 && is_real_token) {  // SWA full->swa translation can yield -1 sentinels
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/attention/test_inkling_attn_prologue_extend_pad.py` added +115/-0
  - runtime: `python/sglang/kernels/jit/csrc/inkling/inkling_attn_prologue_fused.cuh` modified +5/-1
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_inkling_attn_prologue_extend_pad.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50185 - [Doc] cookbook: Add Inkling-2-Small deployment recipes

- Link: https://github.com/sgl-project/sglang/pull/50185
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling.mdx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-small-benchmarks.jsx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx`; associated commits `bf8e5de1ed41`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +1122/-7, 1189 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` added +905/-0 (905 lines); hunks: -0,0 +1,905; `docs/src/snippets/configs/thinkingmachines/inkling-2-small-benchmarks.jsx` added +36/-0 (36 lines); hunks: -0,0 +1,36; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` added +165/-0 (165 lines); hunks: -0,0 +1,165; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6.
- Code diff details:
  - `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` added +905/-0 (905 lines); hunks: -0,0 +1,905
  - `docs/src/snippets/configs/thinkingmachines/inkling-2-small-benchmarks.jsx` added +36/-0 (36 lines); hunks: -0,0 +1,36
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` added +165/-0 (165 lines); hunks: -0,0 +1,165
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx
@@ -0,0 +1,905 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr` literals — engine injects them.
+export const config = {
+  modelName: "Inkling-2-Small",
+  supportedHardware: [
+    "h200", "b200", "b300", "gb200", "gb300", "vera-rubin",
diff -- docs/src/snippets/configs/thinkingmachines/inkling-2-small-benchmarks.jsx
@@ -0,0 +1,36 @@
+// One entry per cell `match` tuple. Values are not filled in yet; an entry
+// with only `match` renders as pending. To add a measurement, give the entry
+// `sglang_version` and `speed: [{ workload: { dataset, isl, osl, max_concurrency },
+// ttft_ms, tpot_ms, tokens_per_sec_per_gpu }]`; for `accuracy`, also add
+// config.accuracyLabels in inkling-2-small.jsx.
+export const benchmarks = [
diff -- docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx
@@ -0,0 +1,165 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` added +905/-0; `docs/src/snippets/configs/thinkingmachines/inkling-2-small-benchmarks.jsx` added +36/-0; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` added +165/-0; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-Small.mdx` modified +0/-1; `docs/cookbook/autoregressive/ThinkingMachines/Inkling.mdx` modified +0/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-small-benchmarks.jsx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #50522 - [Chore] inkling: Bump tml-renderers to 0.4.1

- Link: https://github.com/sgl-project/sglang/pull/50522
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/entrypoints/openai/serving_inkling.py`, `python/sglang/srt/parser/inkling_output.py`, `python/sglang/srt/parser/inkling_renderer.py`, `test/manual/parser/gen_inkling_tmlv0_golden.py`, `test/registered/unit/parser/inkling_tmlv0_golden.json` and 6 files; associated commits `5c51b4690001`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +921/-384, 2045 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/entrypoints/openai/test_serving_inkling.py` modified +52/-24 (76 lines); hunks: -100,20 +100,53 @@ def setUp(self):; -162,30 +195,25 @@ def test_prompt_tail(self):; symbols: setUp, _encode, test_tool_choice_reaches_the_prompt, test_prompt_tail, touching `setUp, _encode, test_tool_choice_reaches_the_prompt`; `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +54/-17 (71 lines); hunks: -16,6 +16,7; -91,8 +92,15 @@ def encode_messages(; symbols: encode_messages, parse_chat_response, stream_chat_chunks, parse_responses_output, touching `encode_messages, parse_chat_response, stream_chat_chunks`; `test/registered/unit/parser/inkling_tmlv0_golden.json` modified +266/-25 (291 lines); hunks: -1,5 +1,5; -93,24 +93,21; `test/registered/unit/parser/test_inkling_renderer.py` modified +200/-21 (221 lines); hunks: -3,7 +3,11; -36,25 +40,12 @@ def test_prompts_match_tmlv0_reference(self):; symbols: test_prompts_match_tmlv0_reference, test_reasoning_content_cannot_mix_with_thinking_parts, test_audio_part_keeps_mm_processor_framing, test_outputs_match_tmlv0_reference, touching `test_prompts_match_tmlv0_reference, test_reasoning_content_cannot_mix_with_thinking_parts, test_audio_part_keeps_mm_processor_framing`.
- Code diff details:
  - `test/registered/unit/entrypoints/openai/test_serving_inkling.py` modified +52/-24 (76 lines); hunks: -100,20 +100,53 @@ def setUp(self):; -162,30 +195,25 @@ def test_prompt_tail(self):; symbols: setUp, _encode, test_tool_choice_reaches_the_prompt, test_prompt_tail
  - `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +54/-17 (71 lines); hunks: -16,6 +16,7; -91,8 +92,15 @@ def encode_messages(; symbols: encode_messages, parse_chat_response, stream_chat_chunks, parse_responses_output
  - `test/registered/unit/parser/inkling_tmlv0_golden.json` modified +266/-25 (291 lines); hunks: -1,5 +1,5; -93,24 +93,21
  - `test/registered/unit/parser/test_inkling_renderer.py` modified +200/-21 (221 lines); hunks: -3,7 +3,11; -36,25 +40,12 @@ def test_prompts_match_tmlv0_reference(self):; symbols: test_prompts_match_tmlv0_reference, test_reasoning_content_cannot_mix_with_thinking_parts, test_audio_part_keeps_mm_processor_framing, test_outputs_match_tmlv0_reference
  - `python/sglang/srt/parser/inkling_renderer.py` modified +124/-86 (210 lines); hunks: -2,6 +2,7; -28,7 +29,6; symbols: load_tml_renderers, render_inkling_messages, render_inkling_assistant_prefix, _to_oss_messages
- Key code excerpts:

```diff
diff -- test/registered/unit/entrypoints/openai/test_serving_inkling.py
@@ -100,20 +100,53 @@ def setUp(self):
-    def _encode(self, messages, **request_kwargs) -> list[int]:
+    def _encode(self, messages, tools=None, **request_kwargs) -> list[int]:
+            tools=tools,
+            tools=[tool.model_dump() for tool in request.tools or ()] or None,
+    def test_tool_choice_reaches_the_prompt(self):
+        """tool_choice and parallel_tool_calls become the instruction appended to
diff -- python/sglang/srt/entrypoints/openai/serving_inkling.py
@@ -16,6 +16,7 @@
+    ToolChoice,
@@ -91,8 +92,15 @@ def encode_messages(
+        tool_choice = request.tool_choice
+        if isinstance(tool_choice, ToolChoice):
+            tool_choice = tool_choice.model_dump()
-            messages, tools=tools, reasoning_effort=reasoning_effort
diff -- test/registered/unit/parser/inkling_tmlv0_golden.json
@@ -1,5 +1,5 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/entrypoints/openai/test_serving_inkling.py` modified +52/-24; `test/registered/unit/parser/inkling_tmlv0_golden.json` modified +266/-25; `test/registered/unit/parser/test_inkling_renderer.py` modified +200/-21; `test/manual/parser/gen_inkling_tmlv0_golden.py` modified +96/-37
  - runtime: `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +54/-17; `python/sglang/srt/parser/inkling_renderer.py` modified +124/-86; `python/sglang/srt/parser/inkling_output.py` modified +123/-44
- Risk and verification: The selected diff files include tests in `test/registered/unit/entrypoints/openai/test_serving_inkling.py`, `test/registered/unit/parser/inkling_tmlv0_golden.json`, `test/registered/unit/parser/test_inkling_renderer.py`, `test/manual/parser/gen_inkling_tmlv0_golden.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41928 - [Fix] [AMD] inkling: Initialize Inkling safely on ROCm

- Link: https://github.com/sgl-project/sglang/pull/41928
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling_common/attn.py`; associated commits `0596e4d77582`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +5/-3, 33 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/attn.py` modified +5/-3 (8 lines); hunks: -6,9 +6,6; -46,10 +43,14; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/attn.py` modified +5/-3 (8 lines); hunks: -6,9 +6,6; -46,10 +43,14; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/attn.py
@@ -6,9 +6,6 @@
-from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
-    is_batch_invariant,
-)
@@ -46,10 +43,14 @@
+    from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
+        is_batch_invariant,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/attn.py` modified +5/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling_common/attn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50526 - [Feat] inkling2: Add all-reduce and exchange kernels

- Link: https://github.com/sgl-project/sglang/pull/50526
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling/inkling_all_reduce.cuh`, `python/sglang/kernels/jit/csrc/inkling2/exchange.cuh`, `python/sglang/kernels/ops/communication/inkling2_comm.py`, `python/sglang/kernels/ops/communication/inkling_all_reduce.py`; associated commits `98c45e11c4f4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +597/-9, 696 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/communication/inkling2_comm.py` added +457/-0 (457 lines); hunks: -0,0 +1,457; symbols: _rank_sum, _device, _symm, _ptrs, touching `_rank_sum, _device, _symm`; `python/sglang/kernels/jit/csrc/inkling2/exchange.cuh` added +111/-0 (111 lines); hunks: -0,0 +1,111; `python/sglang/kernels/jit/csrc/inkling/inkling_all_reduce.cuh` modified +26/-9 (35 lines); hunks: -195,7 +195,8 @@ __global__ __launch_bounds__(1024, 1) void inkling_two_shot_...; -212,6 +213,7 @@ __global__ __launch_bounds__(1024, 1) void inkling_multimem_...; `python/sglang/kernels/ops/communication/inkling_all_reduce.py` modified +3/-0 (3 lines); hunks: -194,6 +194,7 @@ def inkling_multimem_one_shot_fused(; -208,6 +209,7 @@ def inkling_multimem_one_shot_fused(; symbols: inkling_multimem_one_shot_fused, touching `inkling_multimem_one_shot_fused`.
- Code diff details:
  - `python/sglang/kernels/ops/communication/inkling2_comm.py` added +457/-0 (457 lines); hunks: -0,0 +1,457; symbols: _rank_sum, _device, _symm, _ptrs
  - `python/sglang/kernels/jit/csrc/inkling2/exchange.cuh` added +111/-0 (111 lines); hunks: -0,0 +1,111
  - `python/sglang/kernels/jit/csrc/inkling/inkling_all_reduce.cuh` modified +26/-9 (35 lines); hunks: -195,7 +195,8 @@ __global__ __launch_bounds__(1024, 1) void inkling_two_shot_...; -212,6 +213,7 @@ __global__ __launch_bounds__(1024, 1) void inkling_multimem_...
  - `python/sglang/kernels/ops/communication/inkling_all_reduce.py` modified +3/-0 (3 lines); hunks: -194,6 +194,7 @@ def inkling_multimem_one_shot_fused(; -208,6 +209,7 @@ def inkling_multimem_one_shot_fused(; symbols: inkling_multimem_one_shot_fused
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/communication/inkling2_comm.py
@@ -0,0 +1,457 @@
+import torch
+import torch.distributed._symmetric_memory as symm_mem
+import triton
+import triton.language as tl
+from sglang.kernels.jit.utils import (
+    cache_once,
diff -- python/sglang/kernels/jit/csrc/inkling2/exchange.cuh
@@ -0,0 +1,111 @@
+// SPDX-License-Identifier: Apache-2.0
+// RoutedExchange combine: grid barrier with every peer, then each token's
+// top-k rows summed in top-k order (FP32), each row read from its owner rank.
+#include <sgl_kernel/utils.cuh>
+#include <tvm/ffi/container/tensor.h>
+#include "../inkling/inkling_ar_barrier.cuh"
diff -- python/sglang/kernels/jit/csrc/inkling/inkling_all_reduce.cuh
@@ -195,7 +195,8 @@ __global__ __launch_bounds__(1024, 1) void inkling_two_shot_all_reduce_fused_ker
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/communication/inkling2_comm.py` added +457/-0; `python/sglang/kernels/jit/csrc/inkling2/exchange.cuh` added +111/-0; `python/sglang/kernels/jit/csrc/inkling/inkling_all_reduce.cuh` modified +26/-9; `python/sglang/kernels/ops/communication/inkling_all_reduce.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/communication/inkling2_comm.py`, `python/sglang/kernels/jit/csrc/inkling2/exchange.cuh`, `python/sglang/kernels/jit/csrc/inkling/inkling_all_reduce.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50524 - [Feat] inkling2: Add dense-path kernels

- Link: https://github.com/sgl-project/sglang/pull/50524
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling2/gate_sink.cuh`, `python/sglang/kernels/jit/csrc/inkling2/prologue.cuh`, `python/sglang/kernels/jit/csrc/inkling2/sconv.cuh`, `python/sglang/kernels/ops/attention/inkling2_attn.py`, `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` and 14 files; associated commits `70b34f322a91`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +5426/-0, 5440 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` added +961/-0 (961 lines); hunks: -0,0 +1,961; symbols: _lane_sum8, _lane_sum16, _l2_clip, _rms_norm128, touching `_lane_sum8, _lane_sum16, _l2_clip`; `python/sglang/kernels/ops/attention/inkling2_attn_res.py` added +837/-0 (837 lines); hunks: -0,0 +1,837; symbols: AttnResFwdKernel, __init__, local_row, block_offset, touching `AttnResFwdKernel, __init__, local_row`; `python/sglang/kernels/jit/csrc/inkling2/prologue.cuh` added +636/-0 (636 lines); hunks: -0,0 +1,636; `python/sglang/kernels/ops/mamba/inkling2_sconv.py` added +612/-0 (612 lines); hunks: -0,0 +1,612; symbols: _sconv_kernel, _sconv_prefill_kernel, _sconv_module, _cuda_sconv, touching `_sconv_kernel, _sconv_prefill_kernel, _sconv_module`.
- Code diff details:
  - `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` added +961/-0 (961 lines); hunks: -0,0 +1,961; symbols: _lane_sum8, _lane_sum16, _l2_clip, _rms_norm128
  - `python/sglang/kernels/ops/attention/inkling2_attn_res.py` added +837/-0 (837 lines); hunks: -0,0 +1,837; symbols: AttnResFwdKernel, __init__, local_row, block_offset
  - `python/sglang/kernels/jit/csrc/inkling2/prologue.cuh` added +636/-0 (636 lines); hunks: -0,0 +1,636
  - `python/sglang/kernels/ops/mamba/inkling2_sconv.py` added +612/-0 (612 lines); hunks: -0,0 +1,612; symbols: _sconv_kernel, _sconv_prefill_kernel, _sconv_module, _cuda_sconv
  - `python/sglang/kernels/ops/layernorm/inkling2_cute_utils.py` added +395/-0 (395 lines); hunks: -0,0 +1,395; symbols: make_fake_2d_row_major, make_fake_dense_mn, domain_offset_raw_aligned, fma_rn_f32
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/attention/inkling2_attn_prologue.py
@@ -0,0 +1,961 @@
+import torch
+import triton
+import triton.language as tl
+from triton.language.extra import libdevice
+from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit
+from sglang.kernels.numerics import rsqrt_approx_f32
diff -- python/sglang/kernels/ops/attention/inkling2_attn_res.py
@@ -0,0 +1,837 @@
+# ruff: noqa: SIM102
+import operator
+from functools import cache
+from typing import Optional
+import cutlass
+import cutlass.cute as cute
diff -- python/sglang/kernels/jit/csrc/inkling2/prologue.cuh
@@ -0,0 +1,636 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` added +961/-0; `python/sglang/kernels/ops/attention/inkling2_attn_res.py` added +837/-0; `python/sglang/kernels/jit/csrc/inkling2/prologue.cuh` added +636/-0; `python/sglang/kernels/ops/mamba/inkling2_sconv.py` added +612/-0; `python/sglang/kernels/ops/layernorm/inkling2_cute_utils.py` added +395/-0; `python/sglang/kernels/jit/csrc/inkling2/sconv.cuh` added +379/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py`, `python/sglang/kernels/ops/attention/inkling2_attn_res.py`, `python/sglang/kernels/jit/csrc/inkling2/prologue.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50525 - [Feat] inkling2: Add MoE routing, quantization and grouped GEMM kernels

- Link: https://github.com/sgl-project/sglang/pull/50525
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling2/route.cuh`, `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh`, `python/sglang/kernels/jit/csrc/inkling2/routed_rows.cuh`, `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py`, `python/sglang/kernels/ops/gemm/inkling2_mxfp8.py` and 8 files; associated commits `41419ca90007`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +3780/-0, 3788 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` added +1884/-0 (1884 lines); hunks: -0,0 +1,1884; symbols: MaskedSchedulerParams, __init__, __extract_mlir_values__, __new_from_mlir_values__, touching `MaskedSchedulerParams, __init__, __extract_mlir_values__`; `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh` added +530/-0 (530 lines); hunks: -0,0 +1,530; `python/sglang/kernels/ops/moe/inkling2_moe.py` added +407/-0 (407 lines); hunks: -0,0 +1,407; symbols: routed_quant_module, _mxfp8_block, _mxfp8_quantize, mxfp8_quantize, touching `routed_quant_module, _mxfp8_block, _mxfp8_quantize`; `python/sglang/kernels/ops/moe/inkling2_route.py` added +284/-0 (284 lines); hunks: -0,0 +1,284; symbols: _route_topk, _pick, _logsigmoid_renorm8, route_topk, touching `_route_topk, _pick, _logsigmoid_renorm8`.
- Code diff details:
  - `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` added +1884/-0 (1884 lines); hunks: -0,0 +1,1884; symbols: MaskedSchedulerParams, __init__, __extract_mlir_values__, __new_from_mlir_values__
  - `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh` added +530/-0 (530 lines); hunks: -0,0 +1,530
  - `python/sglang/kernels/ops/moe/inkling2_moe.py` added +407/-0 (407 lines); hunks: -0,0 +1,407; symbols: routed_quant_module, _mxfp8_block, _mxfp8_quantize, mxfp8_quantize
  - `python/sglang/kernels/ops/moe/inkling2_route.py` added +284/-0 (284 lines); hunks: -0,0 +1,284; symbols: _route_topk, _pick, _logsigmoid_renorm8, route_topk
  - `python/sglang/kernels/jit/csrc/inkling2/route.cuh` added +244/-0 (244 lines); hunks: -0,0 +1,244
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py
@@ -0,0 +1,1884 @@
+# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: BSD-3-Clause
+# Redistribution and use in source and binary forms, with or without
+# modification, are permitted provided that the following conditions are met:
+# 1. Redistributions of source code must retain the above copyright notice, this
+# list of conditions and the following disclaimer.
diff -- python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh
@@ -0,0 +1,530 @@
+// SPDX-License-Identifier: Apache-2.0
+// NVFP4 / MXFP8 quantization of this rank's routed MoE rows for the grouped
+// GEMMs: one CTA per local row (rows offsets[0]..offsets[E]); NVFP4 splits each
+// 16-value block over split() lanes, MXFP8 gives each lane 16 values. Other rows
+// are left unset.
+#include <sgl_kernel/utils.cuh>
diff -- python/sglang/kernels/ops/moe/inkling2_moe.py
@@ -0,0 +1,407 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` added +1884/-0; `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh` added +530/-0; `python/sglang/kernels/ops/moe/inkling2_moe.py` added +407/-0; `python/sglang/kernels/ops/moe/inkling2_route.py` added +284/-0; `python/sglang/kernels/jit/csrc/inkling2/route.cuh` added +244/-0; `python/sglang/kernels/ops/gemm/inkling2_mxfp8.py` added +170/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py`, `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh`, `python/sglang/kernels/ops/moe/inkling2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47293 - [Fix] unified_cache: Restore Inkling MTP draft state in the direct external linker

- Link: https://github.com/sgl-project/sglang/pull/47293
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py`; associated commits `db12772f0cb7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +424/-56, 632 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` modified +89/-21 (110 lines); hunks: -24,7 +24,7; -38,6 +38,37; symbols: TestInklingUnifiedCacheLinkerKL, setUpClass, test_load_back_after_flush, TestInklingUnifiedCacheLinkerMTP, touching `TestInklingUnifiedCacheLinkerKL, setUpClass, test_load_back_after_flush`; `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py` modified +93/-15 (108 lines); hunks: -452,12 +452,31 @@ def _build_dsa_device_pool_group(; -474,22 +493,44 @@ def _mha_device_pool_entry(; symbols: _build_dsa_device_pool_group, _with_draft_buffers, _mha_device_pool_entry, _mamba_device_pool_entry, touching `_build_dsa_device_pool_group, _with_draft_buffers, _mha_device_pool_entry`; `python/sglang/srt/mem_cache/hicache_auto_size.py` modified +22/-11 (33 lines); hunks: -64,21 +64,32 @@ def _leaf_bytes(pool) -> int:; symbols: _leaf_bytes, _draft_bytes, _sidecar_bytes, _estimate_hicache_bytes, touching `_leaf_bytes, _draft_bytes, _sidecar_bytes`; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +16/-3 (19 lines); hunks: -1954,20 +1954,33 @@ def build_hicache_draft_sidecars(; symbols: build_hicache_draft_sidecars, touching `build_hicache_draft_sidecars`.
- Code diff details:
  - `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` modified +89/-21 (110 lines); hunks: -24,7 +24,7; -38,6 +38,37; symbols: TestInklingUnifiedCacheLinkerKL, setUpClass, test_load_back_after_flush, TestInklingUnifiedCacheLinkerMTP
  - `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py` modified +93/-15 (108 lines); hunks: -452,12 +452,31 @@ def _build_dsa_device_pool_group(; -474,22 +493,44 @@ def _mha_device_pool_entry(; symbols: _build_dsa_device_pool_group, _with_draft_buffers, _mha_device_pool_entry, _mamba_device_pool_entry
  - `python/sglang/srt/mem_cache/hicache_auto_size.py` modified +22/-11 (33 lines); hunks: -64,21 +64,32 @@ def _leaf_bytes(pool) -> int:; symbols: _leaf_bytes, _draft_bytes, _sidecar_bytes, _estimate_hicache_bytes
  - `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +16/-3 (19 lines); hunks: -1954,20 +1954,33 @@ def build_hicache_draft_sidecars(; symbols: build_hicache_draft_sidecars
  - `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +7/-3 (10 lines); hunks: -157,9 +157,13 @@ def prepare(pool, packed_drafts=(), *, sidecar=False):; symbols: prepare
- Key code excerpts:

```diff
diff -- test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py
@@ -24,7 +24,7 @@
-    est_time=300,
+    est_time=500,
@@ -38,6 +38,37 @@
+_SERVER_ARGS = [
+    "--trust-remote-code",
+    "--revision",
diff -- python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py
@@ -452,12 +452,31 @@ def _build_dsa_device_pool_group(
+def _with_draft_buffers(
+    layer_mapping: dict[int, int | tuple[int, ...]],
+    draft_buffer_indices: Sequence[int],
+) -> dict[int, int | tuple[int, ...]]:
+    """Attach packed draft buffers to the pool's last transfer layer; drafts
+    run after the whole target forward, so the last layer bounds their wait."""
diff -- python/sglang/srt/mem_cache/hicache_auto_size.py
@@ -64,21 +64,32 @@ def _leaf_bytes(pool) -> int:
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py` modified +89/-21
  - runtime: `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py` modified +93/-15; `python/sglang/srt/mem_cache/hicache_auto_size.py` modified +22/-11; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +16/-3; `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +7/-3
- Risk and verification: The selected diff files include tests in `test/registered/radix_cache/unified_radix_tree/linker/test_unified_cache_linker_kl_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51048 - [Feat] inkling2: Add the FlashInfer CuTe DSL and DeepGEMM MegaMoE kernel ops

- Link: https://github.com/sgl-project/sglang/pull/51048
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py`, `python/sglang/kernels/ops/gemm/inkling2_mxfp8.py`, `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py`, `python/sglang/kernels/ops/moe/inkling2_flashinfer_moe.py`, `python/sglang/kernels/ops/moe/inkling2_mega_moe.py`; associated commits `c2e9301c5bd5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +311/-62, 425 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/moe/inkling2_flashinfer_moe.py` added +160/-0 (160 lines); hunks: -0,0 +1,160; symbols: up_gate_block16_rows_, Inkling2FlashInferMoE, __init__, mma_scales, touching `up_gate_block16_rows_, Inkling2FlashInferMoE, __init__`; `python/sglang/kernels/ops/moe/inkling2_mega_moe.py` added +145/-0 (145 lines); hunks: -0,0 +1,145; symbols: mega_moe_buffer, Inkling2MegaMoE, __init__, __call__, touching `mega_moe_buffer, Inkling2MegaMoE, __init__`; `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py` modified +0/-45 (45 lines); hunks: -1,54 +1,9; symbols: swizzle_block_scales, swizzled_scale_size, swizzle_weight_scales, _routed_gemm, touching `swizzle_block_scales, swizzled_scale_size, swizzle_weight_scales`; `python/sglang/kernels/ops/gemm/inkling2_mxfp8.py` modified +0/-11 (11 lines); hunks: -4,7 +4,6; -158,13 +157,3 @@ def routed_swiglu_expert_matmul(; symbols: routed_swiglu_expert_matmul, cutlass_weight_scales, touching `routed_swiglu_expert_matmul, cutlass_weight_scales`.
- Code diff details:
  - `python/sglang/kernels/ops/moe/inkling2_flashinfer_moe.py` added +160/-0 (160 lines); hunks: -0,0 +1,160; symbols: up_gate_block16_rows_, Inkling2FlashInferMoE, __init__, mma_scales
  - `python/sglang/kernels/ops/moe/inkling2_mega_moe.py` added +145/-0 (145 lines); hunks: -0,0 +1,145; symbols: mega_moe_buffer, Inkling2MegaMoE, __init__, __call__
  - `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py` modified +0/-45 (45 lines); hunks: -1,54 +1,9; symbols: swizzle_block_scales, swizzled_scale_size, swizzle_weight_scales, _routed_gemm
  - `python/sglang/kernels/ops/gemm/inkling2_mxfp8.py` modified +0/-11 (11 lines); hunks: -4,7 +4,6; -158,13 +157,3 @@ def routed_swiglu_expert_matmul(; symbols: routed_swiglu_expert_matmul, cutlass_weight_scales
  - `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` modified +1/-1 (2 lines); hunks: -1867,7 +1867,7 @@ def routed_swap_matmul(; symbols: routed_swap_matmul
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/moe/inkling2_flashinfer_moe.py
@@ -0,0 +1,160 @@
+"""Inkling2 routed experts on FlashInfer's CuTe DSL swap-AB MoE.
+Coverage: SM100 / SM103, NVFP4 (packed `uint8`) or MXFP8 (`float8_e4m3fn`) expert weights, SiTU,
+at most `max_num_tokens` tokens per call. Activations are quantized per token (4over6 NVFP4) or
+MXFP8 inside the call. The output is this rank's partial sum over its local experts; the caller
+reduces it across EP ranks.
+Weights are the model's tensors, used in place and shared with `Inkling2MegaMoE`
diff -- python/sglang/kernels/ops/moe/inkling2_mega_moe.py
@@ -0,0 +1,145 @@
+"""Inkling2 routed experts on DeepGEMM MegaMoE (sgl-deep-gemm >= 0.2.9).
+Coverage: SM100 / SM103, NVFP4 (packed `uint8`) or MXFP8 (`float8_e4m3fn`) expert weights, SiTU with
+caps (4, 25), experts split over the EP `group`. Every rank passes the same tokens, at most
+`max_num_tokens_per_rank * group.size()`, and gets the output of all experts for all of them.
+Reads the same tensors as `Inkling2FlashInferMoE` (`weight_layout="up_gate_block16"`): w13 rows from
+`up_gate_block16_rows_`, w2 rows plain, block scales from `swizzle_blockscale`.
diff -- python/sglang/kernels/ops/gemm/inkling2_nvfp4.py
@@ -1,54 +1,9 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/moe/inkling2_flashinfer_moe.py` added +160/-0; `python/sglang/kernels/ops/moe/inkling2_mega_moe.py` added +145/-0; `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py` modified +0/-45; `python/sglang/kernels/ops/gemm/inkling2_mxfp8.py` modified +0/-11; `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/moe/inkling2_flashinfer_moe.py`, `python/sglang/kernels/ops/moe/inkling2_mega_moe.py`, `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51231 - [Chore] inkling: Bump tml-renderers to 0.4.2

- Link: https://github.com/sgl-project/sglang/pull/51231
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/parser/inkling_tmlv0_golden.json`; associated commits `1ed3e1d04b25`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +2/-2, 16 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/parser/inkling_tmlv0_golden.json` modified +1/-1 (2 lines); hunks: -1,5 +1,5; `python/pyproject.toml` modified +1/-1 (2 lines); hunks: -90,7 +90,7 @@ dependencies = [.
- Code diff details:
  - `test/registered/unit/parser/inkling_tmlv0_golden.json` modified +1/-1 (2 lines); hunks: -1,5 +1,5
  - `python/pyproject.toml` modified +1/-1 (2 lines); hunks: -90,7 +90,7 @@ dependencies = [
- Key code excerpts:

```diff
diff -- test/registered/unit/parser/inkling_tmlv0_golden.json
@@ -1,5 +1,5 @@
- "source": "tml-renderers==0.4.1 v0.Renderer/v0.Parser; prompts from OpenAIMessage.from_openai_chat_dicts(messages, tools=tools); tool_choice and parallel_tool_calls=false as an i
+ "source": "tml-renderers==0.4.2 v0.Renderer/v0.Parser; prompts from OpenAIMessage.from_openai_chat_dicts(messages, tools=tools); tool_choice and parallel_tool_calls=false as an i
diff -- python/pyproject.toml
@@ -90,7 +90,7 @@ dependencies = [
-  "tml-renderers==0.4.1 ; (sys_platform == 'linux' and (platform_machine == 'x86_64' or platform_machine == 'aarch64')) or (sys_platform == 'darwin' and platform_machine == 'arm64
+  "tml-renderers==0.4.2 ; (sys_platform == 'linux' and (platform_machine == 'x86_64' or platform_machine == 'aarch64')) or (sys_platform == 'darwin' and platform_machine == 'arm64
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/parser/inkling_tmlv0_golden.json` modified +1/-1
  - runtime: `python/pyproject.toml` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/parser/inkling_tmlv0_golden.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51301 - [Feat] inkling2: Render and parse chat through the inkling2 renderer spec

- Link: https://github.com/sgl-project/sglang/pull/51301
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/entrypoints/openai/serving_inkling.py`, `python/sglang/srt/function_call/inkling2_detector.py`, `python/sglang/srt/parser/inkling_output.py`, `python/sglang/srt/parser/inkling_renderer.py`, `test/registered/unit/parser/test_inkling2_renderer.py`; associated commits `c97d47b872c4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +753/-60, 1082 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +27/-35 (62 lines); hunks: -25,16 +25,19; -50,23 +53,29 @@ def __init__(; symbols: InklingChatEncodingAdapter, __init__, encode_messages, parse_chat_response, touching `InklingChatEncodingAdapter, __init__, encode_messages`; `python/sglang/srt/function_call/inkling2_detector.py` added +11/-0 (11 lines); hunks: -0,0 +1,11; symbols: Inkling2Detector, touching `Inkling2Detector`; `test/registered/unit/parser/test_inkling2_renderer.py` added +503/-0 (503 lines); hunks: -0,0 +1,503; symbols: _ids, _parse, _served_tokenizer, encode, touching `_ids, _parse, _served_tokenizer`; `python/sglang/srt/parser/inkling_renderer.py` modified +57/-9 (66 lines); hunks: -15,6 +15,7; -33,33 +34,74; symbols: load_tml_renderers, f, check_served_tokenizer, render_inkling_messages, touching `load_tml_renderers, f, check_served_tokenizer`.
- Code diff details:
  - `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +27/-35 (62 lines); hunks: -25,16 +25,19; -50,23 +53,29 @@ def __init__(; symbols: InklingChatEncodingAdapter, __init__, encode_messages, parse_chat_response
  - `python/sglang/srt/function_call/inkling2_detector.py` added +11/-0 (11 lines); hunks: -0,0 +1,11; symbols: Inkling2Detector
  - `test/registered/unit/parser/test_inkling2_renderer.py` added +503/-0 (503 lines); hunks: -0,0 +1,503; symbols: _ids, _parse, _served_tokenizer, encode
  - `python/sglang/srt/parser/inkling_renderer.py` modified +57/-9 (66 lines); hunks: -15,6 +15,7; -33,33 +34,74; symbols: load_tml_renderers, f, check_served_tokenizer, render_inkling_messages
  - `python/sglang/srt/parser/inkling_output.py` modified +9/-4 (13 lines); hunks: -53,9 +53,10 @@ def __init__(; -199,6 +200,10 @@ def _content_kind_id(self) -> int | None:; symbols: __init__, _content_kind_id, _feed_token, _payload_json
- Key code excerpts:

```diff
diff -- python/sglang/srt/entrypoints/openai/serving_inkling.py
@@ -25,16 +25,19 @@
+    check_served_tokenizer,
-from sglang.srt.parser.inkling_tokenizer import INKLING_SPECIAL_TOKEN_IDS
+# inkling2 shares Inkling's token format; only its auto-choice constraints differ.
+_TOKEN_TOOL_CALL_PARSERS = frozenset({"inkling", "inkling2"})
@@ -50,23 +53,29 @@ def __init__(
+        spec: str = "inkling",
diff -- python/sglang/srt/function_call/inkling2_detector.py
@@ -0,0 +1,11 @@
+from sglang.srt.function_call.base_format_detector import BaseFormatDetector
+from sglang.srt.function_call.inkling_detector import InklingDetector
+class Inkling2Detector(InklingDetector):
+    """InklingDetector's format; automatic tool choice stays unconstrained unless
+    the request or the strict level asks for it."""
+    get_auto_tool_call_structural_tag = (
diff -- test/registered/unit/parser/test_inkling2_renderer.py
@@ -0,0 +1,503 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +27/-35; `python/sglang/srt/function_call/inkling2_detector.py` added +11/-0; `python/sglang/srt/parser/inkling_renderer.py` modified +57/-9; `python/sglang/srt/parser/inkling_output.py` modified +9/-4
  - tests: `test/registered/unit/parser/test_inkling2_renderer.py` added +503/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/parser/test_inkling2_renderer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51302 - [Feat] inkling2: Add SM90 Marlin, expert and MTP kernel ops

- Link: https://github.com/sgl-project/sglang/pull/51302
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py`, `python/sglang/kernels/ops/moe/inkling2_experts_sm90.py`, `python/sglang/kernels/ops/speculative/inkling2_mtp.py`; associated commits `d814a39f470e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +1391/-0, 1410 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` added +585/-0 (585 lines); hunks: -0,0 +1,585; symbols: repack, repack_mxfp8, _workspace, _marlin_route, touching `repack, repack_mxfp8, _workspace`; `python/sglang/kernels/ops/moe/inkling2_experts_sm90.py` added +176/-0 (176 lines); hunks: -0,0 +1,176; symbols: _e2m1_round, _block_error, _fake_quantize_rows, _fake_quantize_chunk, touching `_e2m1_round, _block_error, _fake_quantize_rows`; `python/sglang/kernels/ops/speculative/inkling2_mtp.py` added +160/-0 (160 lines); hunks: -0,0 +1,160; symbols: _mix_rmsnorm, mix_rmsnorm, _bf16, _rnn_gates, touching `_mix_rmsnorm, mix_rmsnorm, _bf16`.
- Code diff details:
  - `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` added +585/-0 (585 lines); hunks: -0,0 +1,585; symbols: repack, repack_mxfp8, _workspace, _marlin_route
  - `python/sglang/kernels/ops/moe/inkling2_experts_sm90.py` added +176/-0 (176 lines); hunks: -0,0 +1,176; symbols: _e2m1_round, _block_error, _fake_quantize_rows, _fake_quantize_chunk
  - `python/sglang/kernels/ops/speculative/inkling2_mtp.py` added +160/-0 (160 lines); hunks: -0,0 +1,160; symbols: _mix_rmsnorm, mix_rmsnorm, _bf16, _rnn_gates
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py
@@ -0,0 +1,585 @@
+"""NVFP4 and MXFP8 expert GEMMs on Hopper through the Marlin MoE kernel (weight-only
+dequantization, BF16 MMA). Activations are fake-quantized to their quantized values
+(NVFP4 without the per-row outer scale). For NVFP4 the Marlin global scale is 1, so
+the BF16 output is the rounded raw accumulator and the outer scales are applied by
+the consumer, like the native path's raw accumulator."""
+import functools
diff -- python/sglang/kernels/ops/moe/inkling2_experts_sm90.py
@@ -0,0 +1,176 @@
+"""Activation fake quantization for the Hopper expert path: NVFP4 and MXFP8 values
+(NVFP4 without the per-row outer scale) are exact in BF16, so a BF16 MMA against the
+dequantized weights forms the block-scaled MMA's products exactly."""
+import torch
+import triton
+import triton.language as tl
diff -- python/sglang/kernels/ops/speculative/inkling2_mtp.py
@@ -0,0 +1,160 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` added +585/-0; `python/sglang/kernels/ops/moe/inkling2_experts_sm90.py` added +176/-0; `python/sglang/kernels/ops/speculative/inkling2_mtp.py` added +160/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py`, `python/sglang/kernels/ops/moe/inkling2_experts_sm90.py`, `python/sglang/kernels/ops/speculative/inkling2_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50186 - [Feat] inkling2: Support Inkling-2-Small

- Link: https://github.com/sgl-project/sglang/pull/50186
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx`, `python/sglang/srt/arg_groups/model_overrides/inkling.py`, `python/sglang/srt/configs/inkling2.py`, `python/sglang/srt/constrained/inkling2_grammar.py`, `python/sglang/srt/layers/quantization/inkling2.py` and 27 files; associated commits `6515ac29d3c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +6398/-52, 6972 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/inkling2_moe.py` added +979/-0 (979 lines); hunks: -0,0 +1,979; symbols: _capped_swiglu, RoutedOutput, Inkling2Gate, __init__, touching `_capped_swiglu, RoutedOutput, Inkling2Gate`; `test/registered/unit/models/test_inkling2.py` added +653/-0 (653 lines); hunks: -0,0 +1,653; symbols: release_config, test_precision_file_is_detected_without_launch_flag, _target, _weights, touching `release_config, test_precision_file_is_detected_without_launch_flag, _target`; `python/sglang/srt/models/inkling_common/inkling2_attn.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: wave_fill_splits, AttentionSources, _stacked, QKL2Clip, touching `wave_fill_splits, AttentionSources, _stacked`; `test/registered/unit/models/test_inkling2_attention_kernels.py` added +559/-0 (559 lines); hunks: -0,0 +1,559; symbols: _bits_equal, _triton_sconv, _track_indices, _meta, touching `_bits_equal, _triton_sconv, _track_indices`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` added +979/-0 (979 lines); hunks: -0,0 +1,979; symbols: _capped_swiglu, RoutedOutput, Inkling2Gate, __init__
  - `test/registered/unit/models/test_inkling2.py` added +653/-0 (653 lines); hunks: -0,0 +1,653; symbols: release_config, test_precision_file_is_detected_without_launch_flag, _target, _weights
  - `python/sglang/srt/models/inkling_common/inkling2_attn.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: wave_fill_splits, AttentionSources, _stacked, QKL2Clip
  - `test/registered/unit/models/test_inkling2_attention_kernels.py` added +559/-0 (559 lines); hunks: -0,0 +1,559; symbols: _bits_equal, _triton_sconv, _track_indices, _meta
  - `python/sglang/srt/models/inkling2.py` added +527/-0 (527 lines); hunks: -0,0 +1,527; symbols: Inkling2DecoderLayer, __init__, forward, _Fp32AsBf16Gather
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/inkling2_moe.py
@@ -0,0 +1,979 @@
+import math
+from functools import partial
+from itertools import groupby
+from types import SimpleNamespace
+from typing import NamedTuple
+import torch
diff -- test/registered/unit/models/test_inkling2.py
@@ -0,0 +1,653 @@
+"""Config, checkpoint loading, logits, vision, and multimodal serving."""
+import base64
+import copy
+import io
+import json
+import sys
diff -- python/sglang/srt/models/inkling_common/inkling2_attn.py
@@ -0,0 +1,577 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe.py` added +979/-0; `python/sglang/srt/models/inkling_common/inkling2_attn.py` added +577/-0; `python/sglang/srt/models/inkling2.py` added +527/-0; `python/sglang/srt/models/inkling2_mtp.py` added +421/-0; `python/sglang/srt/models/inkling2_vision.py` added +356/-0
  - tests: `test/registered/unit/models/test_inkling2.py` added +653/-0; `test/registered/unit/models/test_inkling2_attention_kernels.py` added +559/-0; `test/registered/unit/models/test_inkling2_moe_kernels.py` added +427/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2.py`, `test/registered/unit/models/test_inkling2_attention_kernels.py`, `test/registered/unit/models/test_inkling2_moe_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51552 - [Test] inkling2: Add a GB300 DSPARK e2e test

- Link: https://github.com/sgl-project/sglang/pull/51552
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_inkling2_small_gb300.py`; associated commits `98b6b7c646fe`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +196/-0, 197 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_inkling2_small_gb300.py` added +196/-0 (196 lines); hunks: -0,0 +1,196; symbols: _shapes_image_url, TestInkling2SmallGB300DSpark, setUpClass, tearDownClass, touching `_shapes_image_url, TestInkling2SmallGB300DSpark, setUpClass`.
- Code diff details:
  - `test/registered/e2e/models/test_inkling2_small_gb300.py` added +196/-0 (196 lines); hunks: -0,0 +1,196; symbols: _shapes_image_url, TestInkling2SmallGB300DSpark, setUpClass, tearDownClass
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_inkling2_small_gb300.py
@@ -0,0 +1,196 @@
+"""Inkling-2-Small NVFP4 on four GB300 GPUs, served with the cookbook DSPARK recipe.
+The unit tests under ``test/registered/unit/models/test_inkling2*.py`` cover the
+model pieces in isolation; this one boots the real checkpoint with the flags the
+cookbook recommends, so it catches what only shows up when the pieces meet: a
+startup crash in the DSPARK worker, a MegaMoE / FP4 regression that keeps the
+server healthy while the answers go wrong, and breakage in the image and
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_inkling2_small_gb300.py` added +196/-0
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_inkling2_small_gb300.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51595 - [Perf] inkling2: MegaMoE input for this rank's tokens only

- Link: https://github.com/sgl-project/sglang/pull/51595
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling2.py`, `python/sglang/srt/models/inkling_common/inkling2_attn_res.py`, `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `test/registered/unit/models/test_inkling2_moe_kernels.py`; associated commits `d675c98bc76d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +127/-13, 227 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +48/-10 (58 lines); hunks: -397,6 +397,7 @@ def prepare_mega_moe(self):; -408,27 +409,51 @@ def prepare_mega_moe(self):; symbols: prepare_mega_moe, _forward_mega, mega_token_slice, mega_local_input_rows, touching `prepare_mega_moe, _forward_mega, mega_token_slice`; `test/registered/unit/models/test_inkling2_moe_kernels.py` modified +47/-0 (47 lines); hunks: -14,6 +14,11; -270,6 +275,48 @@ def _quantize_reference(x):; symbols: _quantize_reference, test_mega_moe_local_input_matches_full_batch_rows, touching `_quantize_reference, test_mega_moe_local_input_matches_full_batch_rows`; `python/sglang/srt/models/inkling2.py` modified +14/-2 (16 lines); hunks: -111,12 +111,24 @@ def forward(self, state, positions, forward_batch):; symbols: forward, touching `forward`; `python/sglang/srt/models/inkling_common/inkling2_attn_res.py` modified +15/-1 (16 lines); hunks: -130,11 +130,25 @@ def attention_input(self, layer_idx: int) -> tuple[torch.T...; symbols: attention_input, mlp_input, touching `attention_input, mlp_input`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +48/-10 (58 lines); hunks: -397,6 +397,7 @@ def prepare_mega_moe(self):; -408,27 +409,51 @@ def prepare_mega_moe(self):; symbols: prepare_mega_moe, _forward_mega, mega_token_slice, mega_local_input_rows
  - `test/registered/unit/models/test_inkling2_moe_kernels.py` modified +47/-0 (47 lines); hunks: -14,6 +14,11; -270,6 +275,48 @@ def _quantize_reference(x):; symbols: _quantize_reference, test_mega_moe_local_input_matches_full_batch_rows
  - `python/sglang/srt/models/inkling2.py` modified +14/-2 (16 lines); hunks: -111,12 +111,24 @@ def forward(self, state, positions, forward_batch):; symbols: forward
  - `python/sglang/srt/models/inkling_common/inkling2_attn_res.py` modified +15/-1 (16 lines); hunks: -130,11 +130,25 @@ def attention_input(self, layer_idx: int) -> tuple[torch.T...; symbols: attention_input, mlp_input
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/inkling2_moe.py
@@ -397,6 +397,7 @@ def prepare_mega_moe(self):
+            local_input=envs.SGLANG_OPT_INKLING2_MEGA_MOE_LOCAL_INPUT.get(),
@@ -408,27 +409,51 @@ def prepare_mega_moe(self):
-    def _forward_mega(self, x, weights, ids, combine):
+    def mega_token_slice(self, tokens):
+        """(start, count) of the tokens this rank dispatches to MegaMoE."""
+        per_rank = -(-tokens // self.ep_size)
diff -- test/registered/unit/models/test_inkling2_moe_kernels.py
@@ -14,6 +14,11 @@
+from sglang.srt.models.inkling_common.inkling2_attn_res import (
+    Inkling2AttnRes,
+    Inkling2AttnResState,
+)
+from sglang.srt.models.inkling_common.inkling2_norm import RMSNorm
@@ -270,6 +275,48 @@ def _quantize_reference(x):
diff -- python/sglang/srt/models/inkling2.py
@@ -111,12 +111,24 @@ def forward(self, state, positions, forward_batch):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +48/-10; `python/sglang/srt/models/inkling2.py` modified +14/-2; `python/sglang/srt/models/inkling_common/inkling2_attn_res.py` modified +15/-1
  - tests: `test/registered/unit/models/test_inkling2_moe_kernels.py` modified +47/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2_moe_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51927 - [Doc] cookbook: Add Inkling-2-Mini cookbook

- Link: https://github.com/sgl-project/sglang/pull/51927
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`, `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json`; associated commits `e3e0f2a3f0fb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +745/-2, 772 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` added +600/-0 (600 lines); hunks: -0,0 +1,600; `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx` added +21/-0 (21 lines); hunks: -0,0 +1,21; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` added +106/-0 (106 lines); hunks: -0,0 +1,106; `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json` added +16/-0 (16 lines); hunks: -0,0 +1,16.
- Code diff details:
  - `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` added +600/-0 (600 lines); hunks: -0,0 +1,600
  - `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx` added +21/-0 (21 lines); hunks: -0,0 +1,21
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` added +106/-0 (106 lines); hunks: -0,0 +1,106
  - `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json` added +16/-0 (16 lines); hunks: -0,0 +1,16
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx
@@ -0,0 +1,600 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr` literals — engine injects them.
+export const config = {
+  modelName: "Inkling-2-Mini",
+  supportedHardware: ["h200", "gb300", "rtxpro6000", "rtx5090", "dgx-spark", "mi350x", "mi355x", "tpu7x"],
+  hardware: [
diff -- docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx
@@ -0,0 +1,21 @@
+export const benchmarks = [
+  { match: { hw: "gb300", quant: "nvfp4", strategy: "balanced" } },
+  { match: { hw: "h200" , quant: "nvfp4", strategy: "balanced" } },
+  { match: { hw: "gb300", quant: "nvfp4", strategy: "dspark"   } },
+  { match: { hw: "h200" , quant: "nvfp4", strategy: "dspark"   } },
+  { match: { hw: "tpu7x", quant: "nvfp4", strategy: "balanced" } },
diff -- docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx
@@ -0,0 +1,106 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` added +600/-0; `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx` added +21/-0; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` added +106/-0; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` modified +0/-1
  - runtime: `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json` added +16/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51930 - [Doc] cookbook: Point the Inkling-2-Mini install at its pull request

- Link: https://github.com/sgl-project/sglang/pull/51930
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx`; associated commits `2eb62cf50ca7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-4, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` modified +2/-4 (6 lines); hunks: -12,17 +12,15 @@ tag: NEW.
- Code diff details:
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` modified +2/-4 (6 lines); hunks: -12,17 +12,15 @@ tag: NEW
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx
@@ -12,17 +12,15 @@ tag: NEW
-<Note>Inkling-2-Mini support is not in an SGLang release yet. Install from the `<PR_BRANCH>` branch, or use the `inkling-2-mini` images below.</Note>
-{/* TODO: Replace <PR_BRANCH> with the Inkling-2-Mini pull request branch. */}
+<Note>Inkling-2-Mini support is not in an SGLang release yet. Install from its pull request, [sgl-project/sglang#51926](https://github.com/sgl-project/sglang/pull/51926), or use t
-pip install 'git+https://github.com/sgl-project/sglang.git@<PR_BRANCH>#subdirectory=python'
+pip install 'git+https://github.com/sgl-project/sglang.git@refs/pull/51926/head#subdirectory=python'
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` modified +2/-4
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #51953 - [Doc] cookbook: Use the rtx6000 hardware id for Inkling-2-Mini

- Link: https://github.com/sgl-project/sglang/pull/51953
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`, `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json`; associated commits `a45922399af0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +10/-10, 72 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` modified +6/-6 (12 lines); hunks: -4,10 +4,10; -54,7 +54,7 @@ export const config = {; `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -6,9 +6,9 @@ export const benchmarks = [; `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json` modified +2/-2 (4 lines); hunks: -7,8 +7,8.
- Code diff details:
  - `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` modified +6/-6 (12 lines); hunks: -4,10 +4,10; -54,7 +54,7 @@ export const config = {
  - `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -6,9 +6,9 @@ export const benchmarks = [
  - `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json` modified +2/-2 (4 lines); hunks: -7,8 +7,8
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx
@@ -4,10 +4,10 @@
-  supportedHardware: ["h200", "gb300", "rtxpro6000", "rtx5090", "dgx-spark", "mi350x", "mi355x", "tpu7x"],
+  supportedHardware: ["h200", "gb300", "rtx6000", "rtx5090", "dgx-spark", "mi350x", "mi355x", "tpu7x"],
-    { id: "rtxpro6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
+    { id: "rtx6000", label: "RTX PRO 6000", vram: "96GB", vendor: "blackwell" },
@@ -54,7 +54,7 @@ export const config = {
-    rtxpro6000: "lmsysorg/sglang:inkling-2-mini",
diff -- docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx
@@ -6,9 +6,9 @@ export const benchmarks = [
-  { match: { hw: "rtxpro6000", quant: "nvfp4", strategy: "balanced" },
+  { match: { hw: "rtx6000", quant: "nvfp4", strategy: "balanced" },
-  { match: { hw: "rtxpro6000", quant: "nvfp4", strategy: "dspark" },
+  { match: { hw: "rtx6000", quant: "nvfp4", strategy: "dspark" },
diff -- python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json
@@ -7,8 +7,8 @@
-  {"hw":"rtxpro6000","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini#hw=rtxpro6000&
-  {"hw":"rtxpro6000","mode":"dspark","verified":"verified","gpus":1,"env":{"SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL":"1","SGLANG_OPT_DSV41_DSPARK_MID_FOLD":"1","SGLANG_OPT_DSV4
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` modified +6/-6; `docs/src/snippets/configs/thinkingmachines/inkling-2-mini-benchmarks.jsx` modified +2/-2
  - runtime: `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Mini.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52042 - [Doc] cookbook: Add the Inkling-2 model introductions and hardware tables

- Link: https://github.com/sgl-project/sglang/pull/52042
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`; associated commits `a3f5175144bb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +41/-5, 88 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` modified +2/-2 (4 lines); hunks: -57,8 +57,8 @@ export const config = {; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` modified +21/-2 (23 lines); hunks: -4,6 +4,21 @@ description: "Deploy Inkling-2-Mini with SGLang — verified laun...; -31,7 +46,7 @@ Then run the **Python** output of the command panel below.; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` modified +18/-1 (19 lines); hunks: -3,6 +3,19 @@ title: Inkling-2-Small; -61,7 +74,11 @@ import { Playground } from "/src/snippets/_playground.jsx";.
- Code diff details:
  - `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` modified +2/-2 (4 lines); hunks: -57,8 +57,8 @@ export const config = {
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` modified +21/-2 (23 lines); hunks: -4,6 +4,21 @@ description: "Deploy Inkling-2-Mini with SGLang — verified laun...; -31,7 +46,7 @@ Then run the **Python** output of the command panel below.
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` modified +18/-1 (19 lines); hunks: -3,6 +3,19 @@ title: Inkling-2-Small; -61,7 +74,11 @@ import { Playground } from "/src/snippets/_playground.jsx";
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx
@@ -57,8 +57,8 @@ export const config = {
-    mi350x: "radixark/sglang:dev-inkling-2-mini-mi35x",
-    mi355x: "radixark/sglang:dev-inkling-2-mini-mi35x",
+    mi350x: "lmsysorg/sglang:inkling-2-mini-mi35x",
+    mi355x: "lmsysorg/sglang:inkling-2-mini-mi35x",
diff -- docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx
@@ -4,6 +4,21 @@ description: "Deploy Inkling-2-Mini with SGLang — verified launch commands, wi
+<Callout icon="rocket" color="#d55816">
+SGLang supports Inkling-2-Mini from day 0. See the launch blog post: [SGLang and Miles Add Day-0 Support for Inkling 2](https://www.sglang.io/blog/inkling-2-small-day0-support).
+</Callout>
+| Hardware | Supported | Docker image |
+| --- | --- | --- |
+| B300 / GB300 | Yes | `lmsysorg/sglang:inkling-2-mini` |
diff -- docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx
@@ -3,6 +3,19 @@ title: Inkling-2-Small
+<Callout icon="rocket" color="#d55816">
+SGLang supports Inkling-2-Small from day 0. See the launch blog post: [SGLang and Miles Add Day-0 Support for Inkling 2](https://www.sglang.io/blog/inkling-2-small-day0-support).
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` modified +2/-2; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx` modified +21/-2; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` modified +18/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #52726 - [Feat] [AMD] inkling2: Add the MI35x attention kernels

- Link: https://github.com/sgl-project/sglang/pull/52726
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/attention/inkling2_attn.py`, `python/sglang/kernels/ops/attention/inkling2_attn_hip.py`, `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py`, `test/registered/kernels/ops/attention/test_inkling2_attn_rocm.py`; associated commits `324668d8d5b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +1417/-39, 1695 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/attention/inkling2_attn_hip.py` added +565/-0 (565 lines); hunks: -0,0 +1,565; symbols: _tile_update, _prefix_tile, _bias, _rel_extend_fwd, touching `_tile_update, _prefix_tile, _bias`; `test/registered/kernels/ops/attention/test_inkling2_attn_rocm.py` added +547/-0 (547 lines); hunks: -0,0 +1,547; symbols: _no_grad, _rel, _attention_reference, _paged_problem, touching `_no_grad, _rel, _attention_reference`; `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` modified +47/-3 (50 lines); hunks: -5,9 +5,21; -65,7 +77,7 @@ def _l2_clip(; symbols: _rsqrt_approx, _lane_sum8, _l2_clip, _rms_norm128, touching `_rsqrt_approx, _lane_sum8, _l2_clip`; `python/sglang/kernels/ops/attention/inkling2_attn.py` modified +26/-17 (43 lines); hunks: -4,6 +4,10; -12,23 +16,26; symbols: _sigmoid, _gate_sink_module, _cuda_gate_sink, touching `_sigmoid, _gate_sink_module, _cuda_gate_sink`.
- Code diff details:
  - `python/sglang/kernels/ops/attention/inkling2_attn_hip.py` added +565/-0 (565 lines); hunks: -0,0 +1,565; symbols: _tile_update, _prefix_tile, _bias, _rel_extend_fwd
  - `test/registered/kernels/ops/attention/test_inkling2_attn_rocm.py` added +547/-0 (547 lines); hunks: -0,0 +1,547; symbols: _no_grad, _rel, _attention_reference, _paged_problem
  - `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` modified +47/-3 (50 lines); hunks: -5,9 +5,21; -65,7 +77,7 @@ def _l2_clip(; symbols: _rsqrt_approx, _lane_sum8, _l2_clip, _rms_norm128
  - `python/sglang/kernels/ops/attention/inkling2_attn.py` modified +26/-17 (43 lines); hunks: -4,6 +4,10; -12,23 +16,26; symbols: _sigmoid, _gate_sink_module, _cuda_gate_sink
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/attention/inkling2_attn_hip.py
@@ -0,0 +1,565 @@
+"""Inkling2 extend (prefill) attention with the relative bias for ROCm.
+Logits are qk * scale + rel_bias[t, h, q_pos - kv_pos] for distances below the bias
+extent and qk * scale beyond it, so key tiles that every query of the block sees from
+farther than the extent run as plain attention: no bias, no masks. Prefix keys come
+from the paged cache through kv_indices (relative positions, as the Triton backend
+lays them out; window layers list only their window), the chunk's own keys from the
diff -- test/registered/kernels/ops/attention/test_inkling2_attn_rocm.py
@@ -0,0 +1,547 @@
+"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
+determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""
+import sys
+import pytest
+import torch
+from sglang.test.ci.ci_register import register_amd_ci
diff -- python/sglang/kernels/ops/attention/inkling2_attn_prologue.py
@@ -5,9 +5,21 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/attention/inkling2_attn_hip.py` added +565/-0; `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` modified +47/-3; `python/sglang/kernels/ops/attention/inkling2_attn.py` modified +26/-17
  - tests: `test/registered/kernels/ops/attention/test_inkling2_attn_rocm.py` added +547/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_inkling2_attn_rocm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52727 - [Feat] [AMD] inkling2: Add the MI35x MoE routing and expert GEMM kernels

- Link: https://github.com/sgl-project/sglang/pull/52727
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/gemm/inkling2_linear.py`, `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py`, `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py`, `python/sglang/kernels/ops/moe/inkling2_experts_gluon.py`, `python/sglang/kernels/ops/moe/inkling2_experts_hip.py` and 10 files; associated commits `ad3a9a36abc9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +1897/-72, 2298 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/moe/inkling2_experts_hip.py` added +502/-0 (502 lines); hunks: -0,0 +1,502; symbols: _nvfp4_weight_tile, _mxfp8_weight_tile, _cvt_pairs, _nvfp4_native_tile, touching `_nvfp4_weight_tile, _mxfp8_weight_tile, _cvt_pairs`; `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py` added +407/-0 (407 lines); hunks: -0,0 +1,407; symbols: _no_grad, _rel, _dequant, _sum_splits, touching `_no_grad, _rel, _dequant`; `python/sglang/kernels/ops/moe/inkling2_route_hip.py` added +406/-0 (406 lines); hunks: -0,0 +1,406; symbols: _pick_rows, _logsigmoid_renorm8_rows, _topk_rows, _route_topk_metadata, touching `_pick_rows, _logsigmoid_renorm8_rows, _topk_rows`; `python/sglang/kernels/ops/moe/inkling2_experts_gluon.py` added +322/-0 (322 lines); hunks: -0,0 +1,322; symbols: _cvt_fp4, _dequant, _dequant_mxfp8, _units_tile, touching `_cvt_fp4, _dequant, _dequant_mxfp8`.
- Code diff details:
  - `python/sglang/kernels/ops/moe/inkling2_experts_hip.py` added +502/-0 (502 lines); hunks: -0,0 +1,502; symbols: _nvfp4_weight_tile, _mxfp8_weight_tile, _cvt_pairs, _nvfp4_native_tile
  - `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py` added +407/-0 (407 lines); hunks: -0,0 +1,407; symbols: _no_grad, _rel, _dequant, _sum_splits
  - `python/sglang/kernels/ops/moe/inkling2_route_hip.py` added +406/-0 (406 lines); hunks: -0,0 +1,406; symbols: _pick_rows, _logsigmoid_renorm8_rows, _topk_rows, _route_topk_metadata
  - `python/sglang/kernels/ops/moe/inkling2_experts_gluon.py` added +322/-0 (322 lines); hunks: -0,0 +1,322; symbols: _cvt_fp4, _dequant, _dequant_mxfp8, _units_tile
  - `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` modified +92/-25 (117 lines); hunks: -9,15 +9,18; -270,12 +273,24 @@ def gemv(xq, marlin, out_size, metadata, top_k, tokens, sp...; symbols: gemv, _split_sum, _row_scale, _swiglu_fake_quantize
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/moe/inkling2_experts_hip.py
@@ -0,0 +1,502 @@
+"""NVFP4 and MXFP8 expert GEMMs on ROCm, on rows in source (token, top-k) order.
+Like the Hopper path, activations arrive fake-quantized to their exact NVFP4 / MXFP8
+values and the weights are dequantized in the main loop, so every product matches the
+block-scaled MMA exactly; only the FP32 accumulation order differs. NVFP4 values
+without the outer scale lie in [2^-10, 2688], exact in FP16, so on gfx950 the NVFP4
+GEMM runs FP16 MMA on natively converted weights; MXFP8 weights convert to BF16 with
diff -- test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py
@@ -0,0 +1,407 @@
+"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
+determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""
+import sys
+import pytest
+import torch
+from sglang.test.ci.ci_register import register_amd_ci
diff -- python/sglang/kernels/ops/moe/inkling2_route_hip.py
@@ -0,0 +1,406 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/moe/inkling2_experts_hip.py` added +502/-0; `python/sglang/kernels/ops/moe/inkling2_route_hip.py` added +406/-0; `python/sglang/kernels/ops/moe/inkling2_experts_gluon.py` added +322/-0; `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` modified +92/-25; `python/sglang/kernels/ops/moe/inkling2_route.py` modified +70/-9; `python/sglang/kernels/ops/moe/inkling2_moe.py` modified +39/-23
  - tests: `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py` added +407/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52728 - [Feat] [AMD] inkling2: Add the MI35x norm, sconv and MTP kernels

- Link: https://github.com/sgl-project/sglang/pull/52728
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py`, `python/sglang/kernels/ops/mamba/inkling2_sconv.py`, `python/sglang/kernels/ops/speculative/inkling2_mtp.py`, `python/sglang/kernels/ops/speculative/inkling2_mtp_hip.py`, `test/registered/kernels/ops/speculative/test_inkling2_norm_spec_rocm.py`; associated commits `d3bc4d8b0f63`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +1156/-17, 1312 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py` added +502/-0 (502 lines); hunks: -0,0 +1,502; symbols: _rms_norm_kernel, rms_norm, _l2_clip_kernel, l2_clip, touching `_rms_norm_kernel, rms_norm, _l2_clip_kernel`; `test/registered/kernels/ops/speculative/test_inkling2_norm_spec_rocm.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: _no_grad, _rel, _attn_res_reference, test_block_attention_residual, touching `_no_grad, _rel, _attn_res_reference`; `python/sglang/kernels/ops/speculative/inkling2_mtp_hip.py` added +233/-0 (233 lines); hunks: -0,0 +1,233; symbols: _mix_rmsnorm_last, mix_rmsnorm_last, _rnn_proj_partials, _rnn_gates_split, touching `_mix_rmsnorm_last, mix_rmsnorm_last, _rnn_proj_partials`; `python/sglang/kernels/ops/speculative/inkling2_mtp.py` modified +35/-10 (45 lines); hunks: -5,33 +5,58; symbols: _mix_rmsnorm, _mix_rmsnorm_row, mix_rmsnorm, touching `_mix_rmsnorm, _mix_rmsnorm_row, mix_rmsnorm`.
- Code diff details:
  - `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py` added +502/-0 (502 lines); hunks: -0,0 +1,502; symbols: _rms_norm_kernel, rms_norm, _l2_clip_kernel, l2_clip
  - `test/registered/kernels/ops/speculative/test_inkling2_norm_spec_rocm.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: _no_grad, _rel, _attn_res_reference, test_block_attention_residual
  - `python/sglang/kernels/ops/speculative/inkling2_mtp_hip.py` added +233/-0 (233 lines); hunks: -0,0 +1,233; symbols: _mix_rmsnorm_last, mix_rmsnorm_last, _rnn_proj_partials, _rnn_gates_split
  - `python/sglang/kernels/ops/speculative/inkling2_mtp.py` modified +35/-10 (45 lines); hunks: -5,33 +5,58; symbols: _mix_rmsnorm, _mix_rmsnorm_row, mix_rmsnorm
  - `python/sglang/kernels/ops/mamba/inkling2_sconv.py` modified +5/-0 (5 lines); hunks: -3,6 +3,9; -311,6 +314,8 @@ def _cuda_sconv(; symbols: _cuda_sconv
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py
@@ -0,0 +1,502 @@
+"""Triton RMSNorm, L2 clip and block attention residual for ROCm, where the CuTe DSL
+kernels do not build. All math is FP32 with one final rounding, like the CuTe kernels."""
+import torch
+import triton
+import triton.language as tl
+ATTN_RES_MAX_SOURCES = 16
diff -- test/registered/kernels/ops/speculative/test_inkling2_norm_spec_rocm.py
@@ -0,0 +1,326 @@
+"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
+determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""
+import sys
+import pytest
+import torch
+from sglang.test.ci.ci_register import register_amd_ci
diff -- python/sglang/kernels/ops/speculative/inkling2_mtp_hip.py
@@ -0,0 +1,233 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py` added +502/-0; `python/sglang/kernels/ops/speculative/inkling2_mtp_hip.py` added +233/-0; `python/sglang/kernels/ops/speculative/inkling2_mtp.py` modified +35/-10; `python/sglang/kernels/ops/mamba/inkling2_sconv.py` modified +5/-0
  - tests: `test/registered/kernels/ops/speculative/test_inkling2_norm_spec_rocm.py` added +326/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/speculative/test_inkling2_norm_spec_rocm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51926 - [Feat] inkling2: Support Inkling-2-Mini

- Link: https://github.com/sgl-project/sglang/pull/51926
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini.mdx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx`, `python/sglang/kernels/jit/csrc/inkling/inkling_all_reduce.cuh`, `python/sglang/kernels/jit/csrc/inkling2/routed_quant_sm120.cuh`, `python/sglang/kernels/ops/attention/inkling2_attn.py` and 29 files; associated commits `48177212585e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 69 files, +3274/-227, 5074 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +275/-48 (323 lines); hunks: -5,6 +5,7; -19,6 +20,7; symbols: __init__, _empty_weight, _mega_covers, touching `__init__, _empty_weight, _mega_covers`; `python/sglang/srt/models/inkling2.py` modified +174/-31 (205 lines); hunks: -8,6 +8,9; -31,6 +34,12; symbols: Inkling2DecoderLayer, __init__, forward, _attention_input, touching `Inkling2DecoderLayer, __init__, forward`; `python/sglang/srt/configs/inkling2.py` modified +163/-7 (170 lines); hunks: -1,9 +1,24; -21,6 +36,10 @@ def __init__(; symbols: Inkling2LoopConfig, Inkling2ModelConfig, __init__, touching `Inkling2LoopConfig, Inkling2ModelConfig, __init__`; `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +85/-35 (120 lines); hunks: -213,19 +213,41 @@ def __init__(self, config, layer_id, is_local, prefix=""):; -247,18 +269,23 @@ def __init__(self, config, layer_id, is_local, prefix=""):; symbols: __init__, _pad_heads, _project_sources, touching `__init__, _pad_heads, _project_sources`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +275/-48 (323 lines); hunks: -5,6 +5,7; -19,6 +20,7; symbols: __init__, _empty_weight, _mega_covers
  - `python/sglang/srt/models/inkling2.py` modified +174/-31 (205 lines); hunks: -8,6 +8,9; -31,6 +34,12; symbols: Inkling2DecoderLayer, __init__, forward, _attention_input
  - `python/sglang/srt/configs/inkling2.py` modified +163/-7 (170 lines); hunks: -1,9 +1,24; -21,6 +36,10 @@ def __init__(; symbols: Inkling2LoopConfig, Inkling2ModelConfig, __init__
  - `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +85/-35 (120 lines); hunks: -213,19 +213,41 @@ def __init__(self, config, layer_id, is_local, prefix=""):; -247,18 +269,23 @@ def __init__(self, config, layer_id, is_local, prefix=""):; symbols: __init__, _pad_heads, _project_sources
  - `test/registered/unit/models/test_inkling2.py` modified +115/-1 (116 lines); hunks: -13,7 +13,13; -162,6 +168,77 @@ def release_config():; symbols: release_config, _loop_text_config, test_loop_cache_layout, test_loop_config_loads_through_auto_config
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/inkling2_moe.py
@@ -5,6 +5,7 @@
+import torch.nn.functional as F
@@ -19,6 +20,7 @@
+from sglang.kernels.ops.gemm import inkling2_grouped_sm120 as grouped_sm120
@@ -36,6 +38,7 @@
+from sglang.kernels.ops.moe import inkling2_experts_sm120 as experts_sm120
@@ -55,6 +58,9 @@
diff -- python/sglang/srt/models/inkling2.py
@@ -8,6 +8,9 @@
+from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
+    MultimemAllGatherer,
+)
@@ -31,6 +34,12 @@
+from sglang.srt.models.inkling_common.inkling2_loop import (
+    Inkling2MessageController,
diff -- python/sglang/srt/configs/inkling2.py
@@ -1,9 +1,24 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +275/-48; `python/sglang/srt/models/inkling2.py` modified +174/-31; `python/sglang/srt/configs/inkling2.py` modified +163/-7; `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +85/-35; `python/sglang/srt/models/inkling_common/inkling2_loop.py` added +68/-0; `python/sglang/srt/entrypoints/openai/serving_inkling.py` modified +12/-0
  - tests: `test/registered/unit/models/test_inkling2.py` modified +115/-1
  - docs: `docs/src/snippets/configs/thinkingmachines/inkling-2-mini.jsx` modified +19/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53289 - [CI] inkling2: Run the vision attention unit test eagerly on aarch64 hosts

- Link: https://github.com/sgl-project/sglang/pull/53289
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/models/test_inkling2.py`; associated commits `2ef5a07b3f69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +5/-1, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_inkling2.py` modified +5/-1 (6 lines); hunks: -35,6 +35,7; -614,7 +615,10 @@ def encoder():; symbols: encoder, test_multiple_images_have_independent_attention, touching `encoder, test_multiple_images_have_independent_attention`.
- Code diff details:
  - `test/registered/unit/models/test_inkling2.py` modified +5/-1 (6 lines); hunks: -35,6 +35,7; -614,7 +615,10 @@ def encoder():; symbols: encoder, test_multiple_images_have_independent_attention
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_inkling2.py
@@ -35,6 +35,7 @@
+from sglang.srt.utils.device import is_host_cpu_arm64
@@ -614,7 +615,10 @@ def encoder():
-    with torch.inference_mode():
+    # Workaround for #53277: the 4-gpu-gb300 host g++ rejects Inductor's CPU
+    # -march=armv9-a; drop once that runner has GCC >= 12.
+    stance = "force_eager" if is_host_cpu_arm64() else "default"
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_inkling2.py` modified +5/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53368 - [Perf] [NVIDIA] inkling2: SM120 low-M MoE routing and metadata

- Link: https://github.com/sgl-project/sglang/pull/53368
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling2/moe_route_lowm_sm120.cuh`, `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py`, `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `test/registered/kernels/ops/moe/test_inkling2_route_lowm_sm120.py`, `test/registered/unit/models/test_inkling2_moe_lowm_sm120.py`; associated commits `ddbb891e4244`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +927/-10, 1002 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_inkling2_moe_lowm_sm120.py` added +171/-0 (171 lines); hunks: -0,0 +1,171; symbols: _bitwise, _mlp, _combined, _count_low_m_routes, touching `_bitwise, _mlp, _combined`; `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +71/-10 (81 lines); hunks: -39,6 +39,7; -93,6 +94,10 @@ def _capped_swiglu(gate_up, gammas, gate_cap, up_cap, offsets...; symbols: _capped_swiglu, _has_forward_hooks, RoutedOutput, __init__, touching `_capped_swiglu, _has_forward_hooks, RoutedOutput`; `python/sglang/kernels/jit/csrc/inkling2/moe_route_lowm_sm120.cuh` added +476/-0 (476 lines); hunks: -0,0 +1,476; `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: _require_sm12x, _route_module, can_use_lowm_moe, route_topk_meta_lowm, touching `_require_sm12x, _route_module, can_use_lowm_moe`.
- Code diff details:
  - `test/registered/unit/models/test_inkling2_moe_lowm_sm120.py` added +171/-0 (171 lines); hunks: -0,0 +1,171; symbols: _bitwise, _mlp, _combined, _count_low_m_routes
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +71/-10 (81 lines); hunks: -39,6 +39,7; -93,6 +94,10 @@ def _capped_swiglu(gate_up, gammas, gate_cap, up_cap, offsets...; symbols: _capped_swiglu, _has_forward_hooks, RoutedOutput, __init__
  - `python/sglang/kernels/jit/csrc/inkling2/moe_route_lowm_sm120.cuh` added +476/-0 (476 lines); hunks: -0,0 +1,476
  - `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: _require_sm12x, _route_module, can_use_lowm_moe, route_topk_meta_lowm
  - `test/registered/kernels/ops/moe/test_inkling2_route_lowm_sm120.py` added +60/-0 (60 lines); hunks: -0,0 +1,60; symbols: _bitwise, test_low_m_route_matches_route_metadata
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_inkling2_moe_lowm_sm120.py
@@ -0,0 +1,171 @@
+"""The SM12x low-M MoE path is bitwise equal to the general SM120 expert path."""
+import sys
+from types import SimpleNamespace
+import pytest
+import torch
+from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
diff -- python/sglang/srt/models/inkling_common/inkling2_moe.py
@@ -39,6 +39,7 @@
+from sglang.kernels.ops.moe import inkling2_moe_lowm_sm120 as moe_lowm_sm120
@@ -93,6 +94,10 @@ def _capped_swiglu(gate_up, gammas, gate_cap, up_cap, offsets=None):
+def _has_forward_hooks(*modules):
+    return any(m._forward_hooks or m._forward_pre_hooks for m in modules)
@@ -123,11 +128,14 @@ def __init__(self, config):
-    def forward(self, x):
diff -- python/sglang/kernels/jit/csrc/inkling2/moe_route_lowm_sm120.cuh
@@ -0,0 +1,476 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_inkling2_moe_lowm_sm120.py` added +171/-0; `test/registered/kernels/ops/moe/test_inkling2_route_lowm_sm120.py` added +60/-0
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +71/-10; `python/sglang/kernels/jit/csrc/inkling2/moe_route_lowm_sm120.cuh` added +476/-0; `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` added +109/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2_moe_lowm_sm120.py`, `test/registered/kernels/ops/moe/test_inkling2_route_lowm_sm120.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53369 - [Perf] [NVIDIA] inkling2: SM120 low-M MXFP8 MoE grouped GEMM and BF16 combine

- Link: https://github.com/sgl-project/sglang/pull/53369
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh`, `python/sglang/kernels/jit/csrc/inkling2/sconv.cuh`, `python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py`, `python/sglang/kernels/ops/mamba/inkling2_sconv.py`, `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` and 6 files; associated commits `efe49b44e9d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +631/-5, 747 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +33/-0 (33 lines); hunks: -27,6 +27,9; -857,6 +860,28 @@ def _mxfp8_routed(self, x, dst2src, top_k, gammas, metadata...; symbols: _mxfp8_routed, _forward_sm120_lowm_mxfp8, _forward_sm120_routed, _forward_sm120, touching `_mxfp8_routed, _forward_sm120_lowm_mxfp8, _forward_sm120_routed`; `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh` added +473/-0 (473 lines); hunks: -0,0 +1,473; `python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py` added +46/-0 (46 lines); hunks: -0,0 +1,46; symbols: _require_sm12x, _gemm_module, mxfp8_expert_matmul_lowm, touching `_require_sm12x, _gemm_module, mxfp8_expert_matmul_lowm`; `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` modified +37/-0 (37 lines); hunks: -14,6 +14,18 @@ def _require_sm12x() -> None:; -107,3 +119,28 @@ def route_metadata_lowm(ids, weights, num_experts=_NUM_EXPE...; symbols: _require_sm12x, _combine_module, _route_module, route_metadata_lowm, touching `_require_sm12x, _combine_module, _route_module`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +33/-0 (33 lines); hunks: -27,6 +27,9; -857,6 +860,28 @@ def _mxfp8_routed(self, x, dst2src, top_k, gammas, metadata...; symbols: _mxfp8_routed, _forward_sm120_lowm_mxfp8, _forward_sm120_routed, _forward_sm120
  - `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh` added +473/-0 (473 lines); hunks: -0,0 +1,473
  - `python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py` added +46/-0 (46 lines); hunks: -0,0 +1,46; symbols: _require_sm12x, _gemm_module, mxfp8_expert_matmul_lowm
  - `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` modified +37/-0 (37 lines); hunks: -14,6 +14,18 @@ def _require_sm12x() -> None:; -107,3 +119,28 @@ def route_metadata_lowm(ids, weights, num_experts=_NUM_EXPE...; symbols: _require_sm12x, _combine_module, _route_module, route_metadata_lowm
  - `python/sglang/kernels/ops/mamba/inkling2_sconv.py` modified +22/-3 (25 lines); hunks: -39,6 +39,7 @@ def _sconv_kernel(; -80,7 +81,15 @@ def _sconv_kernel(; symbols: _sconv_kernel, short_convolution, routed_sconv_epilogue
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/inkling2_moe.py
@@ -27,6 +27,9 @@
+from sglang.kernels.ops.gemm.inkling2_moe_gemm_lowm_sm120 import (
+    mxfp8_expert_matmul_lowm,
+)
@@ -857,6 +860,28 @@ def _mxfp8_routed(self, x, dst2src, top_k, gammas, metadata, tokens):
+    def _forward_sm120_lowm_mxfp8(self, x, src2dst, dst2src, gammas, offsets, combine):
+        x_c = x.contiguous()
diff -- python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh
@@ -0,0 +1,473 @@
+// SPDX-License-Identifier: Apache-2.0
+#include <sgl_kernel/tensor.h>
+#include <sgl_kernel/utils.cuh>
+#include <cstdint>
+#include <limits>
+#if !defined(USE_ROCM) && defined(SGL_CUDA_ARCH) && (SGL_CUDA_ARCH < 1200 || SGL_CUDA_ARCH >= 1300)
diff -- python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py
@@ -0,0 +1,46 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +33/-0; `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh` added +473/-0; `python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py` added +46/-0; `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` modified +37/-0; `python/sglang/kernels/ops/mamba/inkling2_sconv.py` modified +22/-3; `python/sglang/kernels/jit/csrc/inkling2/sconv.cuh` modified +9/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh`, `python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53370 - [Perf] [NVIDIA] inkling2: SM120 low-M NVFP4 MoE grouped GEMM and fused quant

- Link: https://github.com/sgl-project/sglang/pull/53370
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh`, `python/sglang/kernels/jit/csrc/inkling2/moe_nvfp4_quant_lowm_sm120.cuh`, `python/sglang/kernels/ops/activation/inkling2_swiglu_quant_lowm_sm120.py`, `python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py`, `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` and 6 files; associated commits `8c6a3e280c38`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +1003/-76, 1214 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +72/-60 (132 lines); hunks: -8,6 +8,9; -29,6 +32,7; symbols: _mxfp8_routed, _forward_sm120_lowm_mxfp8, _forward_sm120_lowm, _forward_sm120_routed, touching `_mxfp8_routed, _forward_sm120_lowm_mxfp8, _forward_sm120_lowm`; `python/sglang/kernels/jit/csrc/inkling2/moe_nvfp4_quant_lowm_sm120.cuh` added +417/-0 (417 lines); hunks: -0,0 +1,417; `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh` modified +360/-0 (360 lines); hunks: -17,6 +17,12 @@ namespace {; -48,6 +54,41 @@ SGL_DEVICE void transpose_4x4(uint4 v, int32_t tid_g, uint32_...; `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` modified +49/-15 (64 lines); hunks: -45,6 +45,22 @@ def _route_module():; -121,26 +137,44 @@ def route_metadata_lowm(ids, weights, num_experts=_NUM_EXP...; symbols: _route_module, _quant_module, can_use_lowm_moe, route_metadata_lowm, touching `_route_module, _quant_module, can_use_lowm_moe`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +72/-60 (132 lines); hunks: -8,6 +8,9; -29,6 +32,7; symbols: _mxfp8_routed, _forward_sm120_lowm_mxfp8, _forward_sm120_lowm, _forward_sm120_routed
  - `python/sglang/kernels/jit/csrc/inkling2/moe_nvfp4_quant_lowm_sm120.cuh` added +417/-0 (417 lines); hunks: -0,0 +1,417
  - `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh` modified +360/-0 (360 lines); hunks: -17,6 +17,12 @@ namespace {; -48,6 +54,41 @@ SGL_DEVICE void transpose_4x4(uint4 v, int32_t tid_g, uint32_...
  - `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` modified +49/-15 (64 lines); hunks: -45,6 +45,22 @@ def _route_module():; -121,26 +137,44 @@ def route_metadata_lowm(ids, weights, num_experts=_NUM_EXP...; symbols: _route_module, _quant_module, can_use_lowm_moe, route_metadata_lowm
  - `python/sglang/kernels/ops/activation/inkling2_swiglu_quant_lowm_sm120.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: _require_sm12x, _swiglu_quant_module, nvfp4_swiglu_quant_bf16_lowm
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/inkling2_moe.py
@@ -8,6 +8,9 @@
+from sglang.kernels.ops.activation.inkling2_swiglu_quant_lowm_sm120 import (
+    nvfp4_swiglu_quant_bf16_lowm,
+)
@@ -29,6 +32,7 @@
+    nvfp4_expert_matmul_lowm_scaled,
@@ -860,31 +864,76 @@ def _mxfp8_routed(self, x, dst2src, top_k, gammas, metadata, tokens):
diff -- python/sglang/kernels/jit/csrc/inkling2/moe_nvfp4_quant_lowm_sm120.cuh
@@ -0,0 +1,417 @@
+// SPDX-License-Identifier: Apache-2.0
+#include <sgl_kernel/tensor.h>
+#include <sgl_kernel/utils.cuh>
+#include "routed_quant.cuh"
+#include <cmath>
+#include <cstdint>
diff -- python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh
@@ -17,6 +17,12 @@ namespace {
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +72/-60; `python/sglang/kernels/jit/csrc/inkling2/moe_nvfp4_quant_lowm_sm120.cuh` added +417/-0; `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh` modified +360/-0; `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` modified +49/-15; `python/sglang/kernels/ops/activation/inkling2_swiglu_quant_lowm_sm120.py` added +57/-0; `python/sglang/kernels/ops/gemm/inkling2_moe_gemm_lowm_sm120.py` modified +31/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/kernels/jit/csrc/inkling2/moe_nvfp4_quant_lowm_sm120.cuh`, `python/sglang/kernels/jit/csrc/inkling2/moe_lowm_sm120.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53532 - [Test] inkling2: Add Inkling-2-Mini e2e test

- Link: https://github.com/sgl-project/sglang/pull/53532
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_inkling2_mini.py`; associated commits `b61f48594ef2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +182/-0, 183 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_inkling2_mini.py` added +182/-0 (182 lines); hunks: -0,0 +1,182; symbols: _shapes_image_url, TestInkling2MiniDSpark, setUpClass, tearDownClass, touching `_shapes_image_url, TestInkling2MiniDSpark, setUpClass`.
- Code diff details:
  - `test/registered/e2e/models/test_inkling2_mini.py` added +182/-0 (182 lines); hunks: -0,0 +1,182; symbols: _shapes_image_url, TestInkling2MiniDSpark, setUpClass, tearDownClass
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_inkling2_mini.py
@@ -0,0 +1,182 @@
+"""Inkling-2-Mini NVFP4 on one Blackwell GPU with DSPARK speculative decoding.
+The unit tests under ``test/registered/unit/models/test_inkling2*.py`` and
+``test_inkling2_loop.py`` cover the looped core in isolation; this one boots the
+real checkpoint, so it catches what only shows up end to end: a loop or DSPARK
+regression that keeps the server healthy while the answers go wrong, and
+breakage in the image and tool-call paths of the chat API.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_inkling2_mini.py` added +182/-0
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_inkling2_mini.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53557 - [Perf] [NVIDIA] inkling2: Gate low-M MXFP8 MoE grouped GEMM on SM121 to T=1

- Link: https://github.com/sgl-project/sglang/pull/53557
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py`, `python/sglang/srt/models/inkling_common/inkling2_moe.py`; associated commits `c17042d2fd03`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +6/-0, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +2/-0 (2 lines); hunks: -893,6 +893,8 @@ def _forward_sm120_lowm(self, x, ids, src2dst, dst2src, gamm...; symbols: _forward_sm120_lowm, touching `_forward_sm120_lowm`; `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` modified +4/-0 (4 lines); hunks: -75,6 +75,10 @@ def can_use_lowm_moe(tokens, experts, top_k, hidden_size, int...; symbols: can_use_lowm_moe, can_use_lowm_mxfp8, route_topk_meta_lowm, touching `can_use_lowm_moe, can_use_lowm_mxfp8, route_topk_meta_lowm`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +2/-0 (2 lines); hunks: -893,6 +893,8 @@ def _forward_sm120_lowm(self, x, ids, src2dst, dst2src, gamm...; symbols: _forward_sm120_lowm
  - `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` modified +4/-0 (4 lines); hunks: -75,6 +75,10 @@ def can_use_lowm_moe(tokens, experts, top_k, hidden_size, int...; symbols: can_use_lowm_moe, can_use_lowm_mxfp8, route_topk_meta_lowm
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/inkling2_moe.py
@@ -893,6 +893,8 @@ def _forward_sm120_lowm(self, x, ids, src2dst, dst2src, gammas, offsets, combine
+        elif not moe_lowm_sm120.can_use_lowm_mxfp8(x.shape[0]):
+            down = self._sm120_mxfp8(x_c, dst2src, gammas, offsets, 8)
diff -- python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py
@@ -75,6 +75,10 @@ def can_use_lowm_moe(tokens, experts, top_k, hidden_size, intermediate_size, dev
+def can_use_lowm_mxfp8(tokens):
+    return current_arch().is_sm(12, 0) or tokens == 1
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +2/-0; `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `python/sglang/kernels/ops/moe/inkling2_moe_lowm_sm120.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53302 - [Perf] [NVIDIA] inkling2: Size SM12x SWA decode/verify tiles to fit one SM wave

- Link: https://github.com/sgl-project/sglang/pull/53302
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py`; associated commits `d03a734b9387`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +110/-4, 167 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +61/-4 (65 lines); hunks: -3,10 +3,13; -16,6 +19,40; symbols: _sm12x_swa_launch_config, _decode_partials, decode_partials, touching `_sm12x_swa_launch_config, _decode_partials, decode_partials`.
- Code diff details:
  - `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +61/-4 (65 lines); hunks: -3,10 +3,13; -16,6 +19,40; symbols: _sm12x_swa_launch_config, _decode_partials, decode_partials
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py
@@ -3,10 +3,13 @@
+from __future__ import annotations
+from sglang.kernels.arch import current_arch
@@ -16,6 +19,40 @@
+def _sm12x_swa_launch_config(
+    *,
+    batch: int,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +61/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53299 - [Perf] [NVIDIA] inkling2: Fuse SM120 block attn_res, loop controller, and RMSNorm

- Link: https://github.com/sgl-project/sglang/pull/53299
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling2/norm_ctrl_sm120.cuh`, `python/sglang/kernels/ops/layernorm/inkling2_norm_ctrl_sm120.py`, `python/sglang/srt/models/inkling2.py`; associated commits `b38abf4280b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +1835/-13, 1903 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling2.py` modified +175/-13 (188 lines); hunks: -7,6 +7,7; -118,6 +119,18 @@ def __init__(self, config, layer_id, quant_config, prefix):; symbols: __init__, _scaled_attn_res_query, _attention_input, _attention_input_sm120, touching `__init__, _scaled_attn_res_query, _attention_input`; `python/sglang/kernels/jit/csrc/inkling2/norm_ctrl_sm120.cuh` added +1313/-0 (1313 lines); hunks: -0,0 +1,1313; `python/sglang/kernels/ops/layernorm/inkling2_norm_ctrl_sm120.py` added +332/-0 (332 lines); hunks: -0,0 +1,332; symbols: _require_sm12x, _module, _blocks_ok, can_use_attn_res_norm_sm120, touching `_require_sm12x, _module, _blocks_ok`.
- Code diff details:
  - `python/sglang/srt/models/inkling2.py` modified +175/-13 (188 lines); hunks: -7,6 +7,7; -118,6 +119,18 @@ def __init__(self, config, layer_id, quant_config, prefix):; symbols: __init__, _scaled_attn_res_query, _attention_input, _attention_input_sm120
  - `python/sglang/kernels/jit/csrc/inkling2/norm_ctrl_sm120.cuh` added +1313/-0 (1313 lines); hunks: -0,0 +1,1313
  - `python/sglang/kernels/ops/layernorm/inkling2_norm_ctrl_sm120.py` added +332/-0 (332 lines); hunks: -0,0 +1,332; symbols: _require_sm12x, _module, _blocks_ok, can_use_attn_res_norm_sm120
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling2.py
@@ -7,6 +7,7 @@
+from sglang.kernels.ops.layernorm import inkling2_norm_ctrl_sm120 as norm_ctrl_sm120
@@ -118,6 +119,18 @@ def __init__(self, config, layer_id, quant_config, prefix):
+        self._qkv_norm_weight = None
+    def _scaled_attn_res_query(self, state, kind):
+        q = state.attn_res.scaled_query(kind, self.layer_id)
+        if q is not None:
diff -- python/sglang/kernels/jit/csrc/inkling2/norm_ctrl_sm120.cuh
@@ -0,0 +1,1313 @@
+// SPDX-License-Identifier: Apache-2.0
+#include <sgl_kernel/tensor.h>
+#include <sgl_kernel/utils.cuh>
+#include <sgl_kernel/warp.cuh>
+#include <cmath>
+#include <cstdint>
diff -- python/sglang/kernels/ops/layernorm/inkling2_norm_ctrl_sm120.py
@@ -0,0 +1,332 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling2.py` modified +175/-13; `python/sglang/kernels/jit/csrc/inkling2/norm_ctrl_sm120.cuh` added +1313/-0; `python/sglang/kernels/ops/layernorm/inkling2_norm_ctrl_sm120.py` added +332/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling2.py`, `python/sglang/kernels/jit/csrc/inkling2/norm_ctrl_sm120.cuh`, `python/sglang/kernels/ops/layernorm/inkling2_norm_ctrl_sm120.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53371 - [Perf] [NVIDIA] inkling2: Fuse SM120 3-source qkvr BF16 GEMV with PDL

- Link: https://github.com/sgl-project/sglang/pull/53371
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling_common/inkling2_attn.py`, `test/registered/unit/models/test_inkling2.py`; associated commits `d35f56e2d690`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +347/-5, 418 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +66/-4 (70 lines); hunks: -4,6 +4,7; -21,19 +22,31; symbols: _project_qkvr, _project_sources, _can_use_qkvr_fast_path, _forward, touching `_project_qkvr, _project_sources, _can_use_qkvr_fast_path`; `test/registered/unit/models/test_inkling2.py` modified +64/-0 (64 lines); hunks: -767,5 +767,69 @@ def test_multimodal_requires_explicit_enable(tmp_path):; symbols: test_multimodal_requires_explicit_enable, test_project_sources_gates_3src_gemv_to_captured_decode_and_verify, _StubQKVR, __init__, touching `test_multimodal_requires_explicit_enable, test_project_sources_gates_3src_gemv_to_captured_decode_and_verify, _StubQKVR`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +66/-4 (70 lines); hunks: -4,6 +4,7; -21,19 +22,31; symbols: _project_qkvr, _project_sources, _can_use_qkvr_fast_path, _forward
  - `test/registered/unit/models/test_inkling2.py` modified +64/-0 (64 lines); hunks: -767,5 +767,69 @@ def test_multimodal_requires_explicit_enable(tmp_path):; symbols: test_multimodal_requires_explicit_enable, test_project_sources_gates_3src_gemv_to_captured_decode_and_verify, _StubQKVR, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/inkling2_attn.py
@@ -4,6 +4,7 @@
+from sglang.kernels.arch import current_arch
@@ -21,19 +22,31 @@
+from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
+from sglang.srt.layers.quantization.unquant import (
+    UnquantizedLinearMethod,
+    get_bf16_gemm_backend,
diff -- test/registered/unit/models/test_inkling2.py
@@ -767,5 +767,69 @@ def test_multimodal_requires_explicit_enable(tmp_path):
+def test_project_sources_gates_3src_gemv_to_captured_decode_and_verify(monkeypatch):
+    """Keep eager short extends/decodes and captured extends on the stacked path."""
+    from sglang.kernels.ops.gemm import sm12x_bf16_gemv
+    from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
+    from sglang.srt.models.inkling_common import inkling2_attn
+    from sglang.srt.models.inkling_common.inkling2_attn import (
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +66/-4
  - tests: `test/registered/unit/models/test_inkling2.py` modified +64/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53096 - [Perf] [NVIDIA] inkling2: Run far keys unmasked and prefetch the bias in Hopper DSpark verify attention

- Link: https://github.com/sgl-project/sglang/pull/53096
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py`, `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py`; associated commits `da411a69a0b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +371/-12, 456 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: _reference_fp64, _reduce_partials, _attention_inputs, _check_partials, touching `_reference_fp64, _reduce_partials, _attention_inputs`; `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +157/-12 (169 lines); hunks: -1,7 +1,11; -53,6 +57,76 @@ def _sm12x_swa_launch_config(; symbols: _sm12x_swa_launch_config, _interior_tile, _bias_tile, _decode_partials, touching `_sm12x_swa_launch_config, _interior_tile, _bias_tile`.
- Code diff details:
  - `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: _reference_fp64, _reduce_partials, _attention_inputs, _check_partials
  - `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +157/-12 (169 lines); hunks: -1,7 +1,11; -53,6 +57,76 @@ def _sm12x_swa_launch_config(; symbols: _sm12x_swa_launch_config, _interior_tile, _bias_tile, _decode_partials
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py
@@ -0,0 +1,214 @@
+"""Inkling 2 Hopper decode attention: split-KV partials against an fp64 reference."""
+import sys
+import types
+import pytest
+import torch
+from sglang.test.ci.ci_register import register_cuda_ci
diff -- python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py
@@ -1,7 +1,11 @@
-sequence (MTP verify). Each split takes an equal share of the sequence's own keys."""
+sequence (MTP verify). Each split takes an equal share of the sequence's own keys.
+On Hopper with a 16-bit cache, a global layer's verify of a block that pads to 32 or
+64 rows gathers each masked tile's bias a tile ahead; at 64 rows the keys at least
+the bias extent behind every query row also run as larger unmasked tiles, and a
+split takes an equal share of the tiles."""
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py` added +214/-0
  - runtime: `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +157/-12
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53891 - [Fix] tests: Pin Inkling HiCache branching coverage to checkpoint level 3

- Link: https://github.com/sgl-project/sglang/pull/53891
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_inkling_small_nvfp4.py`; associated commits `b5349b6238ee`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-0, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_inkling_small_nvfp4.py` modified +3/-0 (3 lines); hunks: -286,6 +286,9 @@ def setUpClass(cls):; symbols: setUpClass, touching `setUpClass`.
- Code diff details:
  - `test/registered/e2e/models/test_inkling_small_nvfp4.py` modified +3/-0 (3 lines); hunks: -286,6 +286,9 @@ def setUpClass(cls):; symbols: setUpClass
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_inkling_small_nvfp4.py
@@ -286,6 +286,9 @@ def setUpClass(cls):
+                # Late branches must retain earlier decode checkpoints on host.
+                "--hybrid-cache-checkpoints-level",
+                "3",
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_inkling_small_nvfp4.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_inkling_small_nvfp4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50187 - [Feat] [AMD] model: Add Inkling-2-Small MI35x support

- Link: https://github.com/sgl-project/sglang/pull/50187
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx`, `python/sglang/cli/_commands/thinkingmachines--Inkling-2-Small.json`, `python/sglang/srt/arg_groups/model_overrides/inkling.py`, `python/sglang/srt/arg_groups/model_overrides/inkling_hip.py`, `python/sglang/srt/models/inkling2.py` and 18 files; associated commits `00c1bf188082`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +1467/-49, 2052 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` added +193/-0 (193 lines); hunks: -0,0 +1,193; symbols: mfma_reorders, prepare_experts, moe_forward, forward_experts, touching `mfma_reorders, prepare_experts, moe_forward`; `test/registered/unit/models/test_inkling2_rocm.py` added +171/-0 (171 lines); hunks: -0,0 +1,171; symbols: _no_grad, test_fused_kv_write_declines_translated_locs, test_apply_wo_ud_matches_hipblaslt, OutProjection, touching `_no_grad, test_fused_kv_write_declines_translated_locs, test_apply_wo_ud_matches_hipblaslt`; `python/sglang/srt/models/inkling_common/inkling2_attn_hip.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: forward, apply_wo_ud, fused_kv_write_buffers, touching `forward, apply_wo_ud, fused_kv_write_buffers`; `python/sglang/srt/models/inkling2_hip.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: _norm, _normed_attn_res, _attention_inputs, attention_input, touching `_norm, _normed_attn_res, _attention_inputs`.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` added +193/-0 (193 lines); hunks: -0,0 +1,193; symbols: mfma_reorders, prepare_experts, moe_forward, forward_experts
  - `test/registered/unit/models/test_inkling2_rocm.py` added +171/-0 (171 lines); hunks: -0,0 +1,171; symbols: _no_grad, test_fused_kv_write_declines_translated_locs, test_apply_wo_ud_matches_hipblaslt, OutProjection
  - `python/sglang/srt/models/inkling_common/inkling2_attn_hip.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: forward, apply_wo_ud, fused_kv_write_buffers
  - `python/sglang/srt/models/inkling2_hip.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: _norm, _normed_attn_res, _attention_inputs, attention_input
  - `python/sglang/srt/models/inkling2_mtp_hip.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: run_rnn_step, folds_step_bias, attach_zero_state, zero_state
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/inkling2_moe_hip.py
@@ -0,0 +1,193 @@
+"""ROCm forward of Inkling2's NVFP4 / MXFP8 experts (Inkling2Experts.uses_hip_path)
+and its fused decode routing."""
+import torch
+from sglang.kernels.ops.communication.inkling2_comm import all_reduce
+from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
+from sglang.kernels.ops.gemm.inkling2_linear import (
diff -- test/registered/unit/models/test_inkling2_rocm.py
@@ -0,0 +1,171 @@
+"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
+determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""
+import sys
+import pytest
+import torch
+from sglang.test.ci.ci_register import register_amd_ci
diff -- python/sglang/srt/models/inkling_common/inkling2_attn_hip.py
@@ -0,0 +1,92 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` added +193/-0; `python/sglang/srt/models/inkling_common/inkling2_attn_hip.py` added +92/-0; `python/sglang/srt/models/inkling2_hip.py` added +84/-0; `python/sglang/srt/models/inkling2_mtp_hip.py` added +81/-0; `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +59/-6; `python/sglang/srt/models/inkling2_mtp.py` modified +29/-6
  - tests: `test/registered/unit/models/test_inkling2_rocm.py` added +171/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2_rocm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52751 - [Feat] [AMD] inkling2: Support Inkling-2-Mini on MI35x

- Link: https://github.com/sgl-project/sglang/pull/52751
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/elementwise/inkling2_loop.py`, `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py`, `python/sglang/kernels/ops/moe/inkling2_experts_hip.py`, `python/sglang/srt/models/inkling_common/inkling2_loop.py`, `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` and 7 files; associated commits `1dfb18c78562`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +52/-15, 161 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` modified +13/-5 (18 lines); hunks: -5,10 +5,7; -156,6 +153,17 @@ def forward_experts(experts, x, weights, ids, combine, rout...; symbols: forward_experts, _route_partials, gate_and_route, touching `forward_experts, _route_partials, gate_and_route`; `python/sglang/srt/models/inkling_common/inkling2_loop.py` modified +5/-1 (6 lines); hunks: -4,6 +4,7; -55,7 +56,10 @@ def mix(; symbols: mix, touching `mix`; `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py` modified +11/-4 (15 lines); hunks: -51,10 +51,17 @@ def _sum_splits(partials, dtype):; -63,7 +70,7 @@ def test_expert_gemm(fmt, tokens, nexp, num_experts):; symbols: _sum_splits, test_expert_gemm, touching `_sum_splits, test_expert_gemm`; `test/registered/kernels/ops/elementwise/test_inkling2_loop.py` modified +8/-2 (10 lines); hunks: -8,10 +8,16.
- Code diff details:
  - `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` modified +13/-5 (18 lines); hunks: -5,10 +5,7; -156,6 +153,17 @@ def forward_experts(experts, x, weights, ids, combine, rout...; symbols: forward_experts, _route_partials, gate_and_route
  - `python/sglang/srt/models/inkling_common/inkling2_loop.py` modified +5/-1 (6 lines); hunks: -4,6 +4,7; -55,7 +56,10 @@ def mix(; symbols: mix
  - `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py` modified +11/-4 (15 lines); hunks: -51,10 +51,17 @@ def _sum_splits(partials, dtype):; -63,7 +70,7 @@ def test_expert_gemm(fmt, tokens, nexp, num_experts):; symbols: _sum_splits, test_expert_gemm
  - `test/registered/kernels/ops/elementwise/test_inkling2_loop.py` modified +8/-2 (10 lines); hunks: -8,10 +8,16
  - `python/sglang/kernels/ops/elementwise/inkling2_loop.py` modified +6/-1 (7 lines); hunks: -222,7 +222,12 @@ def message_controllers(dests, messages, down, gain, forget...; symbols: message_controllers
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling_common/inkling2_moe_hip.py
@@ -5,10 +5,7 @@
-from sglang.kernels.ops.gemm.inkling2_linear import (
-    linear_k_group_partials,
-    uses_k_groups,
-)
+from sglang.kernels.ops.gemm.inkling2_linear import linear_k_group_partials
@@ -156,6 +153,17 @@ def forward_experts(experts, x, weights, ids, combine, route=None, quantized=Non
diff -- python/sglang/srt/models/inkling_common/inkling2_loop.py
@@ -4,6 +4,7 @@
+from sglang.srt.runtime_context import get_platform
@@ -55,7 +56,10 @@ def mix(
-        from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
+        if get_platform().is_hip:
+            from sglang.kernels.ops.layernorm.inkling2_norm_hip import attn_res
+        else:
diff -- test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py
@@ -51,10 +51,17 @@ def _sum_splits(partials, dtype):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` modified +13/-5; `python/sglang/srt/models/inkling_common/inkling2_loop.py` modified +5/-1; `python/sglang/kernels/ops/elementwise/inkling2_loop.py` modified +6/-1; `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` modified +3/-1; `python/sglang/kernels/ops/moe/inkling2_experts_hip.py` modified +4/-0
  - tests: `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py` modified +11/-4; `test/registered/kernels/ops/elementwise/test_inkling2_loop.py` modified +8/-2
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py`, `test/registered/kernels/ops/elementwise/test_inkling2_loop.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54044 - [Feat] [AMD] inkling2: Support deterministic inference on MI35x

- Link: https://github.com/sgl-project/sglang/pull/54044
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/gemm/inkling2_linear.py`, `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py`, `python/sglang/kernels/ops/moe/inkling2_experts_hip.py`, `python/sglang/srt/models/inkling2.py`, `python/sglang/srt/models/inkling_common/inkling2_attn.py` and 7 files; associated commits `be59d5659e8f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +162/-15, 365 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling2.py` modified +17/-6 (23 lines); hunks: -70,6 +70,10 @@ def __init__(self, config, layer_id, quant_config, prefix):; -291,9 +295,12 @@ def _forward(self, state, positions, forward_batch, pass_id...; symbols: __init__, _forward, touching `__init__, _forward`; `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` modified +3/-2 (5 lines); hunks: -14,6 +14,7; -145,7 +146,7 @@ def forward_experts(experts, x, weights, ids, combine, route...; symbols: forward_experts, gate_and_route, touching `forward_experts, gate_and_route`; `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +4/-0 (4 lines); hunks: -288,6 +288,10 @@ def __init__(self, config, layer_id, is_local, prefix=""):; symbols: __init__, touching `__init__`; `python/sglang/srt/models/inkling_common/inkling2_attn_hip.py` modified +2/-0 (2 lines); hunks: -1,6 +1,7; -76,6 +77,7 @@ def apply_wo_ud(layer, x):; symbols: apply_wo_ud, touching `apply_wo_ud`.
- Code diff details:
  - `python/sglang/srt/models/inkling2.py` modified +17/-6 (23 lines); hunks: -70,6 +70,10 @@ def __init__(self, config, layer_id, quant_config, prefix):; -291,9 +295,12 @@ def _forward(self, state, positions, forward_batch, pass_id...; symbols: __init__, _forward
  - `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` modified +3/-2 (5 lines); hunks: -14,6 +14,7; -145,7 +146,7 @@ def forward_experts(experts, x, weights, ids, combine, route...; symbols: forward_experts, gate_and_route
  - `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +4/-0 (4 lines); hunks: -288,6 +288,10 @@ def __init__(self, config, layer_id, is_local, prefix=""):; symbols: __init__
  - `python/sglang/srt/models/inkling_common/inkling2_attn_hip.py` modified +2/-0 (2 lines); hunks: -1,6 +1,7; -76,6 +77,7 @@ def apply_wo_ud(layer, x):; symbols: apply_wo_ud
  - `python/sglang/kernels/ops/gemm/inkling2_linear.py` modified +7/-2 (9 lines); hunks: -235,13 +235,18 @@ def uses_k_groups(; symbols: uses_k_groups
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling2.py
@@ -70,6 +70,10 @@ def __init__(self, config, layer_id, quant_config, prefix):
+        # ROCm: the routed decode epilogue sums in another order than prefill
+        self.routed_epilogue = not (
+            self.fused_norms and get_exec().deterministic.enable_deterministic_inference
+        )
@@ -291,9 +295,12 @@ def _forward(self, state, positions, forward_batch, pass_idx, messages):
-        routed = forward_batch.forward_mode.is_decode() or (
diff -- python/sglang/srt/models/inkling_common/inkling2_moe_hip.py
@@ -14,6 +14,7 @@
+from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
@@ -145,7 +146,7 @@ def forward_experts(experts, x, weights, ids, combine, route=None, quantized=Non
-        if tokens > BF16_COMBINE_MIN_TOKENS:
+        if tokens > BF16_COMBINE_MIN_TOKENS and not is_batch_invariant_mode_enabled():
@@ -169,7 +170,7 @@ def gate_and_route(gate, experts, x):
-    if not (
diff -- python/sglang/srt/models/inkling_common/inkling2_attn.py
@@ -288,6 +288,10 @@ def __init__(self, config, layer_id, is_local, prefix=""):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling2.py` modified +17/-6; `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py` modified +3/-2; `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +4/-0; `python/sglang/srt/models/inkling_common/inkling2_attn_hip.py` modified +2/-0; `python/sglang/kernels/ops/gemm/inkling2_linear.py` modified +7/-2; `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling2.py`, `python/sglang/srt/models/inkling_common/inkling2_moe_hip.py`, `python/sglang/srt/models/inkling_common/inkling2_attn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53303 - [Perf] [NVIDIA] inkling2: Fold the MTP Markov bias GEMV into the draft step kernel on SM12x

- Link: https://github.com/sgl-project/sglang/pull/53303
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling2_mtp.py`; associated commits `5a6176f67241`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +405/-5, 529 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/inkling2_mtp.py` modified +28/-2 (30 lines); hunks: -8,6 +8,7; -26,7 +27,7; symbols: Inkling2MTPHead, __init__, attach_fold, step_bias, touching `Inkling2MTPHead, __init__, attach_fold`.
- Code diff details:
  - `python/sglang/srt/models/inkling2_mtp.py` modified +28/-2 (30 lines); hunks: -8,6 +8,7; -26,7 +27,7; symbols: Inkling2MTPHead, __init__, attach_fold, step_bias
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/inkling2_mtp.py
@@ -8,6 +8,7 @@
+from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
@@ -26,7 +27,7 @@
-from sglang.srt.runtime_context import get_parallel, get_platform
+from sglang.srt.runtime_context import get_exec, get_parallel, get_platform
@@ -43,6 +44,11 @@ def __init__(self, vocab_size, markov_rank, hidden_size, rms_norm_eps):
+        self._fused_step = (
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/inkling2_mtp.py` modified +28/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/inkling2_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53306 - [Feat] [NVIDIA] inkling2: Serve the MXFP8 KV cache on Hopper

- Link: https://github.com/sgl-project/sglang/pull/53306
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx`, `python/sglang/srt/arg_groups/model_overrides/inkling.py`, `python/sglang/srt/models/inkling_common/inkling2_attn.py`, `test/registered/unit/models/test_inkling2.py`, `test/registered/unit/models/test_inkling2_sm90.py`; associated commits `7dda67aeda4a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +343/-39, 613 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_inkling2_sm90.py` modified +78/-0 (78 lines); hunks: -1,11 +1,14; -60,5 +63,80 @@ def test_store_verify_commit_routes_invalid_rows_to_sink(vali...; symbols: test_store_verify_commit_routes_invalid_rows_to_sink, _random_kv, _dequant_mxfp8, test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant, touching `test_store_verify_commit_routes_invalid_rows_to_sink, _random_kv, _dequant_mxfp8`; `test/registered/unit/models/test_inkling2.py` modified +59/-0 (59 lines); hunks: -30,6 +30,7; -605,5 +606,63 @@ def test_epd_rebuild_matches_colocated_expansion():; symbols: test_epd_rebuild_matches_colocated_expansion, test_mxfp8_cache_needs_the_fused_decode_prologue, build, touching `test_epd_rebuild_matches_colocated_expansion, test_mxfp8_cache_needs_the_fused_decode_prologue, build`; `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +46/-1 (47 lines); hunks: -31,6 +31,12; -41,12 +47,16; symbols: wave_fill_splits, _worker_can_decode, _check_mxfp8_decode_prologue, AttentionSources, touching `wave_fill_splits, _worker_can_decode, _check_mxfp8_decode_prologue`; `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` modified +3/-3 (6 lines); hunks: -126,8 +126,8 @@ export const config = {; -136,7 +136,7 @@ export const config = {.
- Code diff details:
  - `test/registered/unit/models/test_inkling2_sm90.py` modified +78/-0 (78 lines); hunks: -1,11 +1,14; -60,5 +63,80 @@ def test_store_verify_commit_routes_invalid_rows_to_sink(vali...; symbols: test_store_verify_commit_routes_invalid_rows_to_sink, _random_kv, _dequant_mxfp8, test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant
  - `test/registered/unit/models/test_inkling2.py` modified +59/-0 (59 lines); hunks: -30,6 +30,7; -605,5 +606,63 @@ def test_epd_rebuild_matches_colocated_expansion():; symbols: test_epd_rebuild_matches_colocated_expansion, test_mxfp8_cache_needs_the_fused_decode_prologue, build
  - `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +46/-1 (47 lines); hunks: -31,6 +31,12; -41,12 +47,16; symbols: wave_fill_splits, _worker_can_decode, _check_mxfp8_decode_prologue, AttentionSources
  - `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` modified +3/-3 (6 lines); hunks: -126,8 +126,8 @@ export const config = {; -136,7 +136,7 @@ export const config = {
  - `python/sglang/srt/arg_groups/model_overrides/inkling.py` modified +21/-16 (37 lines); hunks: -11,6 +11,7; -91,25 +92,29 @@ def _inkling_overrides(server_args: Any, hf_config: Any) ->...; symbols: _inkling_overrides
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_inkling2_sm90.py
@@ -1,11 +1,14 @@
+import functools
+from sglang.kernels.ops.attention import inkling2_decode_attention_sm90 as sm90_attn
+from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8
@@ -60,5 +63,80 @@ def test_store_verify_commit_routes_invalid_rows_to_sink(valid_mask):
+# A global layer at a TP4 rank of Inkling 2 Small: 2 KV heads, 6 query heads each.
+HEADS_K, GROUP, HEAD_DIM, REL_EXTENT, PAGE = 2, 6, 128, 1024, 128
diff -- test/registered/unit/models/test_inkling2.py
@@ -30,6 +30,7 @@
+from sglang.srt.runtime_context import override_platform
@@ -605,5 +606,63 @@ def test_epd_rebuild_matches_colocated_expansion():
+def test_mxfp8_cache_needs_the_fused_decode_prologue():
+    """SM90 and SM120 decode an MXFP8 cache only through the relative-bias decode
+    kernel, so attention without the fused decode prologue fails at construction
+    on any worker that can decode. A PD prefill worker with no role switch and
diff -- python/sglang/srt/models/inkling_common/inkling2_attn.py
@@ -31,6 +31,12 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_inkling2_sm90.py` modified +78/-0; `test/registered/unit/models/test_inkling2.py` modified +59/-0
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +46/-1; `python/sglang/srt/arg_groups/model_overrides/inkling.py` modified +21/-16
  - docs: `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` modified +3/-3
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2_sm90.py`, `test/registered/unit/models/test_inkling2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53301 - [Perf] [NVIDIA] inkling2: SM120 CUDA MXFP8 verify attention

- Link: https://github.com/sgl-project/sglang/pull/53301
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling2/rel_verify_mxfp8_sm120.cuh`, `python/sglang/kernels/ops/attention/inkling2_attn.py`, `python/sglang/kernels/ops/attention/inkling2_rel_verify_mxfp8_sm120.py`, `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py`; associated commits `18e91d62d52e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +2902/-1, 2937 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py` added +1485/-0 (1485 lines); hunks: -0,0 +1,1485; symbols: _poison_kv_pool, _alloc_kv_pool, _make_inputs, _dequant_mxfp8_fp64, touching `_poison_kv_pool, _alloc_kv_pool, _make_inputs`; `python/sglang/kernels/jit/csrc/inkling2/rel_verify_mxfp8_sm120.cuh` added +1103/-0 (1103 lines); hunks: -0,0 +1,1103; `python/sglang/kernels/ops/attention/inkling2_rel_verify_mxfp8_sm120.py` added +248/-0 (248 lines); hunks: -0,0 +1,248; symbols: _is_supported_arch, _require_sm12x, _module, can_use_rel_verify_mxfp8_sm120, touching `_is_supported_arch, _require_sm12x, _module`; `python/sglang/kernels/ops/attention/inkling2_attn.py` modified +29/-0 (29 lines); hunks: -238,6 +238,35 @@ def rel_bias_partials(; symbols: rel_bias_partials, touching `rel_bias_partials`.
- Code diff details:
  - `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py` added +1485/-0 (1485 lines); hunks: -0,0 +1,1485; symbols: _poison_kv_pool, _alloc_kv_pool, _make_inputs, _dequant_mxfp8_fp64
  - `python/sglang/kernels/jit/csrc/inkling2/rel_verify_mxfp8_sm120.cuh` added +1103/-0 (1103 lines); hunks: -0,0 +1,1103
  - `python/sglang/kernels/ops/attention/inkling2_rel_verify_mxfp8_sm120.py` added +248/-0 (248 lines); hunks: -0,0 +1,248; symbols: _is_supported_arch, _require_sm12x, _module, can_use_rel_verify_mxfp8_sm120
  - `python/sglang/kernels/ops/attention/inkling2_attn.py` modified +29/-0 (29 lines); hunks: -238,6 +238,35 @@ def rel_bias_partials(; symbols: rel_bias_partials
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py
@@ -0,0 +1,1485 @@
+"""Parity and host-validation tests for SM120/SM121 MXFP8 verify attention."""
+import ctypes
+import math
+import sys
+from unittest.mock import patch
+import pytest
diff -- python/sglang/kernels/jit/csrc/inkling2/rel_verify_mxfp8_sm120.cuh
@@ -0,0 +1,1103 @@
+// SPDX-License-Identifier: Apache-2.0
+#if defined(SGL_CUDA_ARCH) && SGL_CUDA_ARCH != 1200 && SGL_CUDA_ARCH != 1210
+#error "inkling2/rel_verify_mxfp8_sm120.cuh requires SM120 or SM121"
+#endif
+#include <sgl_kernel/tensor.h>
+#include <sgl_kernel/utils.h>
diff -- python/sglang/kernels/ops/attention/inkling2_rel_verify_mxfp8_sm120.py
@@ -0,0 +1,248 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py` added +1485/-0
  - runtime: `python/sglang/kernels/jit/csrc/inkling2/rel_verify_mxfp8_sm120.cuh` added +1103/-0; `python/sglang/kernels/ops/attention/inkling2_rel_verify_mxfp8_sm120.py` added +248/-0; `python/sglang/kernels/ops/attention/inkling2_attn.py` modified +29/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53372 - [Perf] [NVIDIA] inkling2: Source-group qkvr weights to avoid 3x-FLOP prefill

- Link: https://github.com/sgl-project/sglang/pull/53372
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/inkling2.py`, `python/sglang/srt/models/inkling_common/inkling2_attn.py`, `test/registered/unit/models/test_inkling2.py`; associated commits `0037bf7a3f82`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +1164/-69, 1399 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_inkling2.py` modified +834/-4 (838 lines); hunks: -4,17 +4,17; -26,14 +26,21; symbols: build, _qkvr_target, _dyadic, _raw_qkvr_tensors, touching `build, _qkvr_target, _dyadic`; `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +162/-44 (206 lines); hunks: -63,6 +63,23; -202,25 +219,27 @@ def __init__(self, config, layer_id, is_local, prefix=""):; symbols: wave_fill_splits, __init__, _decode_prologue, kvqr_to_canonical, touching `wave_fill_splits, __init__, _decode_prologue`; `python/sglang/srt/models/inkling2.py` modified +155/-18 (173 lines); hunks: -1,5 +1,6; -29,6 +30,14; symbols: forward, _load_legacy_packed_qkvr, _should_skip_weight, load_weights, touching `forward, _load_legacy_packed_qkvr, _should_skip_weight`.
- Code diff details:
  - `test/registered/unit/models/test_inkling2.py` modified +834/-4 (838 lines); hunks: -4,17 +4,17; -26,14 +26,21; symbols: build, _qkvr_target, _dyadic, _raw_qkvr_tensors
  - `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +162/-44 (206 lines); hunks: -63,6 +63,23; -202,25 +219,27 @@ def __init__(self, config, layer_id, is_local, prefix=""):; symbols: wave_fill_splits, __init__, _decode_prologue, kvqr_to_canonical
  - `python/sglang/srt/models/inkling2.py` modified +155/-18 (173 lines); hunks: -1,5 +1,6; -29,6 +30,14; symbols: forward, _load_legacy_packed_qkvr, _should_skip_weight, load_weights
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_inkling2.py
@@ -4,17 +4,17 @@
+from contextlib import contextmanager
+import torch.nn.functional as F
-from sglang.srt.configs.inkling2 import (
-    Inkling2ModelConfig,
-)
+from sglang.srt.configs.inkling2 import Inkling2ModelConfig
diff -- python/sglang/srt/models/inkling_common/inkling2_attn.py
@@ -63,6 +63,23 @@
+QKVR_SHARD_K = 0
+QKVR_SHARD_V = 1
+QKVR_SHARD_Q = 2
+QKVR_SHARD_R = 3
+QKVR_SHARD_GATE = 4
+QKVR_SHARD_SINK = 5
diff -- python/sglang/srt/models/inkling2.py
@@ -1,5 +1,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_inkling2.py` modified +834/-4
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +162/-44; `python/sglang/srt/models/inkling2.py` modified +155/-18
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55109 - [Fix] tests: Initialize device capability in the inkling2 anchored attention fixture

- Link: https://github.com/sgl-project/sglang/pull/55109
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/models/test_inkling2_attention_kernels.py`; associated commits `5bbf7c14b976`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_inkling2_attention_kernels.py` modified +1/-0 (1 lines); hunks: -384,6 +384,7 @@ def _setup(monkeypatch, page_size, committed, query_lens, ma...; symbols: _setup, touching `_setup`.
- Code diff details:
  - `test/registered/unit/models/test_inkling2_attention_kernels.py` modified +1/-0 (1 lines); hunks: -384,6 +384,7 @@ def _setup(monkeypatch, page_size, committed, query_lens, ma...; symbols: _setup
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_inkling2_attention_kernels.py
@@ -384,6 +384,7 @@ def _setup(monkeypatch, page_size, committed, query_lens, mapping, device="cpu")
+    backend.device_capability = torch.cuda.get_device_capability()
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_inkling2_attention_kernels.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2_attention_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52630 - [Perf] kernels: add device::math::rcp_nr_ftz and use in inkling2 routed_quant

- Link: https://github.com/sgl-project/sglang/pull/52630
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh`; associated commits `dba7e1dd5d0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +22/-3, 50 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh` modified +6/-3 (9 lines); hunks: -4,6 +4,7; -44,13 +45,15 @@ template.
- Code diff details:
  - `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh` modified +6/-3 (9 lines); hunks: -4,6 +4,7; -44,13 +45,15 @@ template
- Key code excerpts:

```diff
diff -- python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh
@@ -4,6 +4,7 @@
+#include <sgl_kernel/math.cuh>
@@ -44,13 +45,15 @@ template <int E>
-  float decoder = __fdiv_rn(1.0f, encoder);
+  float decoder = device::math::rcp_nr_ftz(encoder);
-  float inverse6 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale6, decoder)), kFltMax);
-  float inverse4 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale4, decoder)), kFltMax);
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh` modified +6/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51888 - [Perf] Inkling2: add small tiles for routed NVFP4 GEMMs

- Link: https://github.com/sgl-project/sglang/pull/51888
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py`, `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py`, `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `test/registered/unit/models/test_inkling2_moe_kernels.py`; associated commits `03f22dbf07b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +136/-20, 290 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_inkling2_moe_kernels.py` modified +33/-6 (39 lines); hunks: -104,14 +104,22 @@ def test_route_metadata_cuda_matches_triton(monkeypatch, t...; -124,10 +132,18 @@ def test_cute_routed_gemm_matches_reference(tokens, skewed...; symbols: test_route_metadata_cuda_matches_triton, test_cute_routed_gemm_matches_reference, touching `test_route_metadata_cuda_matches_triton, test_cute_routed_gemm_matches_reference`; `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +2/-0 (2 lines); hunks: -746,6 +746,7 @@ def _nvfp4_routed(self, x, dst2src, top_k, gammas, counts, o...; -761,6 +762,7 @@ def _nvfp4_routed(self, x, dst2src, top_k, gammas, counts, o...; symbols: _nvfp4_routed, touching `_nvfp4_routed`; `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py` modified +62/-6 (68 lines); hunks: -3,7 +3,18; -19,20 +30,55 @@ def _routed_gemm(device, rows, weight, scales, counts, offse...; symbols: _routed_gemm, routed_expert_matmul, touching `_routed_gemm, routed_expert_matmul`; `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` modified +39/-8 (47 lines); hunks: -874,7 +874,9 @@ def kernel(; -1775,11 +1777,15 @@ def _compute_grid(; symbols: kernel, _compute_grid, _RoutedSwapGemm, __init__, touching `kernel, _compute_grid, _RoutedSwapGemm`.
- Code diff details:
  - `test/registered/unit/models/test_inkling2_moe_kernels.py` modified +33/-6 (39 lines); hunks: -104,14 +104,22 @@ def test_route_metadata_cuda_matches_triton(monkeypatch, t...; -124,10 +132,18 @@ def test_cute_routed_gemm_matches_reference(tokens, skewed...; symbols: test_route_metadata_cuda_matches_triton, test_cute_routed_gemm_matches_reference
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +2/-0 (2 lines); hunks: -746,6 +746,7 @@ def _nvfp4_routed(self, x, dst2src, top_k, gammas, counts, o...; -761,6 +762,7 @@ def _nvfp4_routed(self, x, dst2src, top_k, gammas, counts, o...; symbols: _nvfp4_routed
  - `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py` modified +62/-6 (68 lines); hunks: -3,7 +3,18; -19,20 +30,55 @@ def _routed_gemm(device, rows, weight, scales, counts, offse...; symbols: _routed_gemm, routed_expert_matmul
  - `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` modified +39/-8 (47 lines); hunks: -874,7 +874,9 @@ def kernel(; -1775,11 +1777,15 @@ def _compute_grid(; symbols: kernel, _compute_grid, _RoutedSwapGemm, __init__
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_inkling2_moe_kernels.py
@@ -104,14 +104,22 @@ def test_route_metadata_cuda_matches_triton(monkeypatch, tokens, skewed):
-    "tokens,skewed,width",
-    [(1, False, 4608), (16, False, 4608), (256, False, 4608), (512, True, 4608)]
-    + [(64, False, 2304), (512, True, 2304)],
+    "tokens,skewed,width,max_expert_rows",
+    [(1, False, 4608, None), (16, False, 4608, None)]
+    + [(256, False, 4608, None), (512, True, 4608, None)]
diff -- python/sglang/srt/models/inkling_common/inkling2_moe.py
@@ -746,6 +746,7 @@ def _nvfp4_routed(self, x, dst2src, top_k, gammas, counts, offsets, schedule):
+            max_expert_rows=x.shape[0],
@@ -761,6 +762,7 @@ def _nvfp4_routed(self, x, dst2src, top_k, gammas, counts, offsets, schedule):
+            max_expert_rows=x.shape[0],
diff -- python/sglang/kernels/ops/gemm/inkling2_nvfp4.py
@@ -3,7 +3,18 @@
-def _routed_gemm(device, rows, weight, scales, counts, offsets, schedule, quantize):
+def _routed_gemm(
+    device,
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_inkling2_moe_kernels.py` modified +33/-6
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +2/-0; `python/sglang/kernels/ops/gemm/inkling2_nvfp4.py` modified +62/-6; `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` modified +39/-8
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2_moe_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54660 - [Perf] [NVIDIA] inkling2: Run far keys unmasked and prefetch the bias in Hopper DSpark verify on an MXFP8 KV cache

- Link: https://github.com/sgl-project/sglang/pull/54660
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py`, `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py`, `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py`, `test/registered/unit/models/test_inkling2_sm90.py`; associated commits `5efb435ac575`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +139/-37, 312 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_inkling2_sm90.py` modified +3/-3 (6 lines); hunks: -89,9 +89,9 @@ def test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant...; symbols: test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant, touching `test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant`; `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +61/-25 (86 lines); hunks: -2,10 +2,10; -70,13 +70,19 @@ def _interior_tile(; symbols: _interior_tile, _decode_partials, touching `_interior_tile, _decode_partials`; `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py` modified +74/-9 (83 lines); hunks: -115,6 +115,40 @@ def _check_partials(partials, inputs, window):; -138,6 +172,34 @@ def test_decode_partials_matches_reference(heads_q, heads_k...; symbols: _check_partials, _mxfp8_cache, test_decode_partials_matches_reference, test_mxfp8_verify_matches_reference, touching `_check_partials, _mxfp8_cache, test_decode_partials_matches_reference`; `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py` modified +1/-0 (1 lines); hunks: -399,6 +399,7 @@ def _run_forced_splits(; symbols: _run_forced_splits, touching `_run_forced_splits`.
- Code diff details:
  - `test/registered/unit/models/test_inkling2_sm90.py` modified +3/-3 (6 lines); hunks: -89,9 +89,9 @@ def test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant...; symbols: test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant
  - `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +61/-25 (86 lines); hunks: -2,10 +2,10; -70,13 +70,19 @@ def _interior_tile(; symbols: _interior_tile, _decode_partials
  - `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py` modified +74/-9 (83 lines); hunks: -115,6 +115,40 @@ def _check_partials(partials, inputs, window):; -138,6 +172,34 @@ def test_decode_partials_matches_reference(heads_q, heads_k...; symbols: _check_partials, _mxfp8_cache, test_decode_partials_matches_reference, test_mxfp8_verify_matches_reference
  - `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py` modified +1/-0 (1 lines); hunks: -399,6 +399,7 @@ def _run_forced_splits(; symbols: _run_forced_splits
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_inkling2_sm90.py
@@ -89,9 +89,9 @@ def test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant(qlen, monkeypatch
-    # A BF16 verify of 16 to 64 rows splits its keys into unmasked interior tiles,
-    # so its partials differ from the MXFP8 cache's; keep both on the masked tiles.
-    monkeypatch.setattr(sm90_attn, "_verify_path", lambda *_: (0, False))
+    # On 33 to 64 rows an MXFP8 cache can take 128-key interior tiles where BF16
+    # takes 64-key ones, so the partials would differ; keep both on the masked tiles.
+    monkeypatch.setattr(sm90_attn, "_verify_path", lambda *_: (0, 0, False))
diff -- python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py
@@ -2,10 +2,10 @@
-On Hopper with a 16-bit cache, a global layer's verify of a block that pads to 32 or
-64 rows gathers each masked tile's bias a tile ahead; at 64 rows the keys at least
-the bias extent behind every query row also run as larger unmasked tiles, and a
-split takes an equal share of the tiles."""
+On Hopper, a global layer's verify of a block that pads to 32 or 64 rows gathers each
+masked tile's bias a tile ahead; at 64 rows the keys at least the bias extent behind
diff -- test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py
@@ -115,6 +115,40 @@ def _check_partials(partials, inputs, window):
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_inkling2_sm90.py` modified +3/-3; `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py` modified +74/-9; `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py` modified +1/-0
  - runtime: `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +61/-25
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2_sm90.py`, `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py`, `test/registered/kernels/ops/attention/test_inkling2_rel_verify_mxfp8_sm120.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55606 - [Perf] [NVIDIA] inkling2: Add SM90 grouped prefill and compact decode MoE kernels

- Link: https://github.com/sgl-project/sglang/pull/55606
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py`, `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `test/registered/unit/models/test_inkling2_sm90.py`; associated commits `721fa4c20061`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +3696/-40, 3825 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_inkling2_sm90.py` modified +867/-1 (868 lines); hunks: -12,7 +12,7; -138,5 +138,871 @@ def test_decode_partials_reads_mxfp8_cache_as_its_bf16_deq...; symbols: test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant, _make_raw_weights, _make_marlin_moe_weights, _make_routing_ids, touching `test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant, _make_raw_weights, _make_marlin_moe_weights`; `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +278/-38 (316 lines); hunks: -44,7 +44,6; -69,6 +68,7; symbols: _forward_prefill, _combine_marlin_partials, _forward_source_grouped, _forward_source_decode_compact, touching `_forward_prefill, _combine_marlin_partials, _forward_source_grouped`; `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` modified +535/-1 (536 lines); hunks: -10,12 +10,18; -45,6 +51,22; symbols: repack, swiglu_fake_quantize_mxfp8, _is_sm90_device, uses_grouped_gemm, touching `repack, swiglu_fake_quantize_mxfp8, _is_sm90_device`.
- Code diff details:
  - `test/registered/unit/models/test_inkling2_sm90.py` modified +867/-1 (868 lines); hunks: -12,7 +12,7; -138,5 +138,871 @@ def test_decode_partials_reads_mxfp8_cache_as_its_bf16_deq...; symbols: test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant, _make_raw_weights, _make_marlin_moe_weights, _make_routing_ids
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +278/-38 (316 lines); hunks: -44,7 +44,6; -69,6 +68,7; symbols: _forward_prefill, _combine_marlin_partials, _forward_source_grouped, _forward_source_decode_compact
  - `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` modified +535/-1 (536 lines); hunks: -10,12 +10,18; -45,6 +51,22; symbols: repack, swiglu_fake_quantize_mxfp8, _is_sm90_device, uses_grouped_gemm
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_inkling2_sm90.py
@@ -12,7 +12,7 @@
-register_cuda_ci(est_time=65, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-large")
@@ -138,5 +138,871 @@ def test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant(qlen, monkeypatch
+_E2M1_TABLE = [
+    0.0,
+    0.5,
diff -- python/sglang/srt/models/inkling_common/inkling2_moe.py
@@ -44,7 +44,6 @@
-from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
@@ -69,6 +68,7 @@
+from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
@@ -806,15 +806,278 @@ def _forward_prefill(self, x, weights, ids, exchange):
+    def _combine_marlin_partials(self, partial_fn, tokens, width, out_dtype, combine):
+        group = get_parallel().moe_ep_group
diff -- python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py
@@ -10,12 +10,18 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_inkling2_sm90.py` modified +867/-1
  - runtime: `python/sglang/srt/models/inkling_common/inkling2_moe.py` modified +278/-38; `python/sglang/kernels/ops/gemm/inkling2_marlin_sm90.py` modified +535/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_inkling2_sm90.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57181 - [Refactor] inkling: Write and commit verify conv windows at request-unit scratch rows

- Link: https://github.com/sgl-project/sglang/pull/57181
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/inkling/inkling_ar_fused_decode.cuh`, `python/sglang/kernels/jit/csrc/inkling/inkling_attn_prologue_fused.cuh`, `python/sglang/kernels/jit/csrc/inkling2/prologue.cuh`, `python/sglang/kernels/jit/csrc/inkling2/sconv.cuh`, `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` and 18 files; associated commits `01cd8bc72e28`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +906/-27, 1528 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +96/-3 (99 lines); hunks: -67,6 +67,10; -98,6 +102,9 @@ class InklingShortConvMetadata(msgspec.Struct):; symbols: InklingShortConvMetadata, InklingShortConvAttnBackend, __init__, _alloc_graph_buffers, touching `InklingShortConvMetadata, InklingShortConvAttnBackend, __init__`; `python/sglang/srt/models/inkling_common/attn.py` modified +8/-0 (8 lines); hunks: -23,6 +23,7; -519,6 +520,7 @@ def _fused_attn_prologue_verify(self, q, k, v, forward_batch...; symbols: _fused_attn_prologue_verify, forward, touching `_fused_attn_prologue_verify, forward`; `python/sglang/srt/models/inkling_common/sconv.py` modified +6/-0 (6 lines); hunks: -131,6 +131,11 @@ def _intermediate_window(self) -> torch.Tensor:; -232,6 +237,7 @@ def _save_intermediate_conv_windows(; symbols: _intermediate_window, verify_scratch_rows, _weight_2d, _save_intermediate_conv_windows, touching `_intermediate_window, verify_scratch_rows, _weight_2d`; `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +5/-0 (5 lines); hunks: -7,6 +7,7; -266,6 +267,9 @@ def ar_sconv_norm_fusable(; symbols: ar_sconv_norm_fusable, ar_sconv_norm_fused, touching `ar_sconv_norm_fusable, ar_sconv_norm_fused`.
- Code diff details:
  - `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +96/-3 (99 lines); hunks: -67,6 +67,10; -98,6 +102,9 @@ class InklingShortConvMetadata(msgspec.Struct):; symbols: InklingShortConvMetadata, InklingShortConvAttnBackend, __init__, _alloc_graph_buffers
  - `python/sglang/srt/models/inkling_common/attn.py` modified +8/-0 (8 lines); hunks: -23,6 +23,7; -519,6 +520,7 @@ def _fused_attn_prologue_verify(self, q, k, v, forward_batch...; symbols: _fused_attn_prologue_verify, forward
  - `python/sglang/srt/models/inkling_common/sconv.py` modified +6/-0 (6 lines); hunks: -131,6 +131,11 @@ def _intermediate_window(self) -> torch.Tensor:; -232,6 +237,7 @@ def _save_intermediate_conv_windows(; symbols: _intermediate_window, verify_scratch_rows, _weight_2d, _save_intermediate_conv_windows
  - `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +5/-0 (5 lines); hunks: -7,6 +7,7; -266,6 +267,9 @@ def ar_sconv_norm_fusable(; symbols: ar_sconv_norm_fusable, ar_sconv_norm_fused
  - `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +3/-0 (3 lines); hunks: -505,6 +505,9 @@ def _decode_prologue(; symbols: _decode_prologue
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py
@@ -67,6 +67,10 @@
+from sglang.srt.layers.attention.linear.utils import (
+    select_verify_intermediate_state_indices,
+    verify_scratch_source_rows,
+)
@@ -98,6 +102,9 @@ class InklingShortConvMetadata(msgspec.Struct):
+    # Target verify: each request's verify scratch row (int32) for the conv-window
diff -- python/sglang/srt/models/inkling_common/attn.py
@@ -23,6 +23,7 @@
+from sglang.srt.model_executor.forward_context import get_attn_backend
@@ -519,6 +520,7 @@ def _fused_attn_prologue_verify(self, q, k, v, forward_batch, log_scaling_tau=No
+            inter_rows=self.k_sconv.verify_scratch_rows(forward_batch),
@@ -772,6 +774,12 @@ def forward(
+            # Verify window saves are 16-byte stores; the unfused convs write any
+            # layout.
diff -- python/sglang/srt/models/inkling_common/sconv.py
@@ -131,6 +131,11 @@ def _intermediate_window(self) -> torch.Tensor:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` modified +96/-3; `python/sglang/srt/models/inkling_common/attn.py` modified +8/-0; `python/sglang/srt/models/inkling_common/sconv.py` modified +6/-0; `python/sglang/srt/models/inkling_common/kernels/comm.py` modified +5/-0; `python/sglang/srt/models/inkling_common/inkling2_attn.py` modified +3/-0; `python/sglang/srt/models/inkling_common/inkling2_sconv.py` modified +2/-0
  - tests: `test/registered/kernels/ops/attention/test_inkling_verify_scratch_rows.py` added +375/-0; `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` modified +152/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_inkling_verify_scratch_rows.py`, `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57461 - [Doc] [TPU] cookbook: Match the Inkling-2-Small TPU7x recipe to sglang-torchtpu main

- Link: https://github.com/sgl-project/sglang/pull/57461
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx`, `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx`; associated commits `948588f773cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +17/-77, 162 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` modified +12/-72 (84 lines); hunks: -147,7 +147,7 @@ export const config = {; -185,23 +185,15 @@ export const config = {; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` modified +5/-5 (10 lines); hunks: -57,9 +57,9 @@ For how to launch the image, see [Install → Method 3: Using Do...; -95,7 +95,7 @@ import { Playground } from "/src/snippets/_playground.jsx";.
- Code diff details:
  - `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` modified +12/-72 (84 lines); hunks: -147,7 +147,7 @@ export const config = {; -185,23 +185,15 @@ export const config = {
  - `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` modified +5/-5 (10 lines); hunks: -57,9 +57,9 @@ For how to launch the image, see [Install → Method 3: Using Do...; -95,7 +95,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx
@@ -147,7 +147,7 @@ export const config = {
-            disableReason: "sglang-torchtpu does not support the unified memory pool.",
+            disableReason: "Not validated with Inkling-2-Small on TPU7x; its recipe uses the static KV pool.",
@@ -185,23 +185,15 @@ export const config = {
-    // TPU7x offloads the host tier through the raiden DMA engine (fused page
-    // layout); it has no storage tier, so only the host tier is offered there.
+    // Hidden on TPU7x: its DSpark recipe runs without the prefix cache, which
diff -- docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx
@@ -57,9 +57,9 @@ For how to launch the image, see [Install → Method 3: Using Docker](../../../d
-Pick your hardware to generate the launch command. Each platform ships a **Balanced** recipe (plain decode) and a **DSpark** recipe (speculative decoding on the bundled MTP draft
+Pick your hardware to generate the launch command. Each GPU platform ships a **Balanced** recipe (plain decode) and a **DSpark** recipe (speculative decoding on the bundled MTP dr
-Every recipe enables the `inkling` reasoning parser and the Inkling-2-Small tool-call parser, which is named `inkling2` in SGLang and `inkling` in sglang-torchtpu.
+Every recipe enables the `inkling` reasoning parser and the `inkling2` tool-call parser.
@@ -95,7 +95,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-**Multimodal.** The recipes pass `--enable-multimodal` so the server accepts image inputs; drop it for text-only serving.
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx` modified +12/-72; `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx` modified +5/-5
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/thinkingmachines/inkling-2-small.jsx`, `docs/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #57882 - [Test] inkling: Fix the request-unit verify commit test after #57830

- Link: https://github.com/sgl-project/sglang/pull/57882
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py`; associated commits `18453132a0f9`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +5/-2, 21 patch lines available.

- `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` modified +5/-2 (7 lines); hunks: -1169,8 +1169,8 @@ def _check_request_unit_verify_commit(self, direct, graph):; -1280,6 +1280,9 @@ def verify():; symbols: _check_request_unit_verify_commit, verify

```diff
diff -- test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py
@@ -1169,8 +1169,8 @@ def _check_request_unit_verify_commit(self, direct, graph):
-        # Request rows 1, 2, 3 hold units 2, 3, 1; unit 0 is the padding sink.
-        table = torch.tensor([-1, 2, 3, 1], dtype=torch.int32, device="cuda")
+        # Request rows 1, 2, 3 hold units 2, 3, 1; row 0 names the padding sink, unit 0.
+        table = torch.tensor([0, 2, 3, 1], dtype=torch.int32, device="cuda")
@@ -1280,6 +1280,9 @@ def verify():
+                        runner_ids=SimpleNamespace(
```

### PR #54503 - [Fix] [AMD] inkling2: Allow --dp-size replicas and reject attention data parallelism

- Link: https://github.com/sgl-project/sglang/pull/54503
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/inkling.py`, `python/sglang/srt/models/inkling2.py`; associated commits `c70f3ca4ecb0`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +103/-49, 221 patch lines available.

- `python/sglang/srt/models/inkling2.py` modified +8/-3 (11 lines); hunks: -615,9 +615,14 @@ def __init__(self, config: Inkling2MMConfig, quant_config=N...; symbols: __init__
- `python/sglang/srt/arg_groups/model_overrides/inkling.py` modified +8/-2 (10 lines); hunks: -12,7 +12,7; -56,6 +56,12 @@ def _inkling_overrides(server_args: Any, hf_config: Any) -> d...; symbols: _inkling_overrides

```diff
diff -- python/sglang/srt/models/inkling2.py
@@ -615,9 +615,14 @@ def __init__(self, config: Inkling2MMConfig, quant_config=None, prefix: str = ""
-        # Encoder data parallelism replicates the vision tower; the LLM rejects DP.
-        if get_parallel().dp_size != 1 and not self.encoder_only:
-            raise ValueError("Inkling2 does not support data parallel inference")
+        # --dp-size replicas each get their own TP group, so they need nothing here.
+        # Attention DP splits tokens inside the TP group, but the experts reduce
+        # over the whole group (moe_dp_size == 1) without gathering them first.
diff -- python/sglang/srt/arg_groups/model_overrides/inkling.py
@@ -12,7 +12,7 @@
-from sglang.srt.runtime_context import get_platform
+from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
@@ -56,6 +56,12 @@ def _inkling_overrides(server_args: Any, hf_config: Any) -> dict:
+        # Fails before any scheduler launches; models/inkling2.py keeps the same check.
+        if attn_dp_enabled_of(cfg) and not cfg.encoder_only:
+            raise ValueError(
```

### PR #57624 - [Test] [NVIDIA] inkling2: Cover the 32-row MXFP8 verify on SM90 and note the WIDE tiles and register cap

- Link: https://github.com/sgl-project/sglang/pull/57624
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py`, `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py`; associated commits `7aa2dd559b2e`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +32/-14, 77 patch lines available.

- `test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py` modified +27/-13 (40 lines); hunks: -174,29 +174,43 @@ def test_decode_partials_matches_reference(heads_q, heads_...; symbols: test_decode_partials_matches_reference, test_mxfp8_verify_matches_reference
- `python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py` modified +5/-1 (6 lines); hunks: -196,6 +196,7 @@ def _decode_partials(; -438,7 +439,10 @@ def decode_partials(; symbols: _decode_partials, decode_partials

```diff
diff -- test/registered/kernels/ops/attention/test_inkling2_decode_partials_sm90.py
@@ -174,29 +174,43 @@ def test_decode_partials_matches_reference(heads_q, heads_k, qlen, window, page)
-def test_mxfp8_verify_matches_reference(monkeypatch, splits):
-    """A global layer's verify (64 rows, 2 KV heads) on an MXFP8 cache dequantizes every
-    key with its own slot's scale byte for its 32 channels, K's for K and V's for V, on
-    each KV head, in wide (at 1 and 7 splits), 64-key and masked tiles alike; any split
-    count partitions them, with sequences of each kind in one batch, and no slot past a
-    sequence is read."""
diff -- python/sglang/kernels/ops/attention/inkling2_decode_attention_sm90.py
@@ -196,6 +196,7 @@ def _decode_partials(
+        # With WIDE > 0, the unmasked tiles are WIDE keys where a sequence has enough.
@@ -438,7 +439,10 @@ def decode_partials(
-        # capped. MXFP8 64-row launches spill 6-10 registers under the cap.
+        # capped. MXFP8 64-row launches spill 6-10 registers under the cap; uncapped
+        # they ran 3-4% faster at 16-64 sequences x 1 KV head from 32K keys, but 1-4%
+        # slower at 2 KV heads or at 1 sequence below 32K keys (H200), and sequence
```

### PR #54493 - [Fix] [AMD] inkling2: Fit the split-K partials' pipeline stages to the device LDS

- Link: https://github.com/sgl-project/sglang/pull/54493
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/gemm/inkling2_linear.py`, `test/registered/kernels/ops/gemm/test_inkling2_rocm_lds.py`; associated commits `75b1acbc8f1d`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +242/-1, 269 patch lines available.

- `test/registered/kernels/ops/gemm/test_inkling2_rocm_lds.py` added +183/-0 (183 lines); hunks: -0,0 +1,183; symbols: arch, _compile_partials, test_k_group_partials_fit_lds, test_router_tile_overflows_gfx942_at_three_stages
- `python/sglang/kernels/ops/gemm/inkling2_linear.py` modified +59/-1 (60 lines); hunks: -1,3 +1,5; -10,6 +12,12; symbols: _k_group_blocks, lds_layout, fit_num_stages, lds_bytes

```diff
diff -- test/registered/kernels/ops/gemm/test_inkling2_rocm_lds.py
@@ -0,0 +1,183 @@
+"""Inkling2's split-K linear kernels fit the LDS of every ROCm target they launch on:
+compiled offline for gfx942 (64 KB) and gfx950 (160 KB), no GPU needed."""
+import sys
+import pytest
+import torch
+import triton
diff -- python/sglang/kernels/ops/gemm/inkling2_linear.py
@@ -1,3 +1,5 @@
+import functools
@@ -10,6 +12,12 @@
+# gfx950's 160 KB LDS fits every stage count the router reaches, so when every
+# visible GPU is gfx950 the launch keeps its stages without reading device metadata.
+_all_gfx95 = _is_hip and all(
+    "gfx95" in torch.cuda.get_device_properties(i).gcnArchName
```

### PR #60457 - [Fix] inkling: Fix test_inkling_checkpoint_indices after #56648

- Link: https://github.com/sgl-project/sglang/pull/60457
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py`; associated commits `9da80b824bfc`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +13/-0, 27 patch lines available.

- `test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py` modified +13/-0 (13 lines); hunks: -800,6 +800,13 @@ def _allocate_production_draft_buffers(self, multilayer, tr...; -1038,6 +1045,12 @@ def capture_graph(key, run_once, **kwargs):; symbols: _allocate_production_draft_buffers, _make_draft_checkpoint_runner, capture_graph

```diff
diff -- test/registered/kernels/ops/attention/test_inkling_checkpoint_indices.py
@@ -800,6 +800,13 @@ def _allocate_production_draft_buffers(self, multilayer, tracking):
+            stack.enter_context(
+                patch.object(
+                    eagle.EAGLEDraftExtendCudaGraphRunner,
+                    "captures_top1",
+                    return_value=False,
+                )
```

### PR #58434 - [Perf] [NVIDIA] inkling2: Reduce controller mix JIT specializations

- Link: https://github.com/sgl-project/sglang/pull/58434
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/elementwise/inkling2_loop.py`, `test/registered/kernels/ops/elementwise/test_inkling2_loop.py`; associated commits `ff6177547bc7`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +20/-5, 74 patch lines available.

- `python/sglang/kernels/ops/elementwise/inkling2_loop.py` modified +10/-3 (13 lines); hunks: -99,7 +99,7 @@ def _controller_down(; -116,7 +116,8 @@ def _controller_mix(; symbols: _controller_down, _controller_mix, message_controllers
- `test/registered/kernels/ops/elementwise/test_inkling2_loop.py` modified +10/-2 (12 lines); hunks: -38,15 +38,23 @@ def test_message_controllers_match_unfused_chain(tokens, lay...; symbols: test_message_controllers_match_unfused_chain, test_message_controllers_tile_count_boundaries, test_message_controllers_any_rank, _check

```diff
diff -- python/sglang/kernels/ops/elementwise/inkling2_loop.py
@@ -99,7 +99,7 @@ def _controller_down(
-@triton.jit
+@triton.jit(do_not_specialize=["TILES"])
@@ -116,7 +116,8 @@ def _controller_mix(
-    COLS: tl.constexpr,
+    TILES,
+    STATIC_TILES: tl.constexpr,
diff -- test/registered/kernels/ops/elementwise/test_inkling2_loop.py
@@ -38,15 +38,23 @@ def test_message_controllers_match_unfused_chain(tokens, layout):
+@pytest.mark.parametrize("tokens", [16, 17, 4096, 4097])
+def test_message_controllers_tile_count_boundaries(tokens):
+    _check(tokens, "views", RANK)
-def _check(tokens, layout, rank):
+def test_message_controllers_single_controller_multi_tile():
+    _check(8192, "views", RANK, num=1)
```

### PR #55900 - [Fix] [AMD] inkling2: Keep router ids in range on non-finite rows

- Link: https://github.com/sgl-project/sglang/pull/55900
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/moe/inkling2_route.py`, `python/sglang/kernels/ops/moe/inkling2_route_hip.py`, `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py`, `test/registered/kernels/ops/moe/test_inkling_router_nonfinite.py`; associated commits `7465d02dd0da`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +96/-3, 135 patch lines available.

- `test/registered/kernels/ops/moe/test_inkling_router_nonfinite.py` added +60/-0 (60 lines); hunks: -0,0 +1,60; symbols: _neg_nan, test_route_topk_ids_stay_in_range, test_sigmoid_gate_ids_stay_in_range
- `test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py` modified +23/-0 (23 lines); hunks: -288,6 +288,29 @@ def test_router_matches_exact_sigmoid_selection():; symbols: test_router_matches_exact_sigmoid_selection, test_route_topk_metadata_ids_stay_in_range_on_non_finite_rows, test_dynamic_conv_projection_partials
- `python/sglang/kernels/ops/moe/inkling2_route.py` modified +4/-1 (5 lines); hunks: -73,7 +73,10 @@ def _topk_row(; symbols: _topk_row
- `python/sglang/kernels/ops/moe/inkling2_route_hip.py` modified +3/-1 (4 lines); hunks: -77,7 +77,9 @@ def _topk_rows(; symbols: _topk_rows

```diff
diff -- test/registered/kernels/ops/moe/test_inkling_router_nonfinite.py
@@ -0,0 +1,60 @@
+"""Inkling's shared Triton routers keep expert ids in range on rows whose selection is a negative NaN
+(inf - inf across the split-K partials, as a non-finite hidden row produces); the batch's finite rows keep
+their experts."""
+import sys
+import pytest
+import torch
diff -- test/registered/kernels/ops/moe/test_inkling2_moe_rocm.py
@@ -288,6 +288,29 @@ def test_router_matches_exact_sigmoid_selection():
+@pytest.mark.parametrize("bad", ["neg_nan_row", "inf_minus_inf"])
+def test_route_topk_metadata_ids_stay_in_range_on_non_finite_rows(bad):
+    """route_topk_metadata (the ROCm decode router's multi-row top-k) keeps expert ids in [0, 384) on a
+    negative-NaN row (inf - inf across the split-K partials), and the batch's finite rows keep their
+    experts; route_topk's own case is in test_inkling_router_nonfinite.py."""
+    from sglang.kernels.ops.moe.inkling2_route_hip import route_topk_metadata
diff -- python/sglang/kernels/ops/moe/inkling2_route.py
@@ -73,7 +73,10 @@ def _topk_row(
```

### PR #55905 - [Perf] [AMD] inkling2: single-read attention residual, stacked norm weights read as a view

- Link: https://github.com/sgl-project/sglang/pull/55905
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/layernorm/inkling2_attn_res_1pass_hip.py`, `python/sglang/kernels/ops/layernorm/inkling2_attn_res_decode.hip`, `python/sglang/kernels/ops/layernorm/inkling2_attn_res_decode_hip.py`, `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py`, `python/sglang/srt/models/inkling2.py` and 7 files; associated commits `960e269650cb`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +1114/-24, 1238 patch lines available.

- `test/registered/unit/models/test_inkling2.py` modified +50/-0 (50 lines); hunks: -1467,5 +1467,55 @@ def batch_transfer_sync_read(self, *args):; symbols: batch_transfer_sync_read, test_stack_into_rows_keeps_reloads_visible, test_rocm_prepare_loop_stacks_qkv_norms, norm
- `python/sglang/srt/models/inkling2.py` modified +16/-10 (26 lines); hunks: -412,6 +412,15 @@ def _compute_lm_head(; -531,18 +540,15 @@ def forward(self, input_ids, positions, forward_batch, inp...; symbols: _compute_lm_head, _stack_into_rows, Inkling2CausalLLM, __init__
- `python/sglang/kernels/ops/layernorm/inkling2_attn_res_1pass_hip.py` added +302/-0 (302 lines); hunks: -0,0 +1,302; symbols: _loads, _logits, _softmax, _acc
- `python/sglang/kernels/ops/layernorm/inkling2_attn_res_decode.hip` added +296/-0 (296 lines); hunks: -0,0 +1,296
- `test/registered/kernels/ops/speculative/test_inkling2_norm_spec_rocm.py` modified +269/-6 (275 lines); hunks: -9,7 +9,7; -42,9 +42,10 @@ def _attn_res_reference(sources, addend, queries, normalize):; symbols: _attn_res_reference, test_block_attention_residual, test_split_attention_residual_graph_replay_is_deterministic, test_markov_step_fold_matches_addmm_bias
- `python/sglang/kernels/ops/layernorm/inkling2_attn_res_decode_hip.py` added +135/-0 (135 lines); hunks: -0,0 +1,135; symbols: _Args, _load, _fits, takes
- `python/sglang/kernels/ops/layernorm/inkling2_norm_hip.py` modified +46/-8 (54 lines); hunks: -8,6 +8,9; -353,10 +356,12 @@ def _attn_res_split_kernel(; symbols: _attn_res_split_kernel, _split_chunk, attn_res

```diff
diff -- test/registered/unit/models/test_inkling2.py
@@ -1467,5 +1467,55 @@ def batch_transfer_sync_read(self, *args):
+def test_stack_into_rows_keeps_reloads_visible():
+    """Norm weights stacked after loading stay rows of the stack: a reload into a
+    parameter (param.data.copy_) updates the stack, which captured graphs read."""
+    from sglang.srt.models.inkling2 import _stack_into_rows
+    params = [nn.Parameter(torch.full((4,), float(i))) for i in range(3)]
+    stacked = _stack_into_rows(params)
diff -- python/sglang/srt/models/inkling2.py
@@ -412,6 +412,15 @@ def _compute_lm_head(
+def _stack_into_rows(params):
+    """Stack parameters into one tensor and make each parameter its row, so a reload
+    (param.data.copy_) updates the stack in place."""
+    stacked = torch.stack([p.data for p in params])
+    for param, row in zip(params, stacked):
+        param.data = row
diff -- python/sglang/kernels/ops/layernorm/inkling2_attn_res_1pass_hip.py
@@ -0,0 +1,302 @@
```

### PR #55907 - [Perf] [AMD] Inkling-2-Small: tuned BF16 GEMM rows for gfx950 TP8

- Link: https://github.com/sgl-project/sglang/pull/55907
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/utils/aiter_tuned_configs/bf16/inkling2_small_tp8.csv`; associated commits `63cc2e288458`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +311/-0, 82 patch lines available.

- `python/sglang/srt/utils/aiter_tuned_configs/bf16/inkling2_small_tp8.csv` added +250/-0 (250 lines)

### PR #58804 - [Perf] [AMD] inkling2: Tune the gfx950 target-verify attention and prologue launches

- Link: https://github.com/sgl-project/sglang/pull/58804
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/attention/inkling2_attn_hip.py`, `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py`, `test/registered/kernels/ops/attention/test_inkling2_verify_launch.py`; associated commits `72533a9f61bf`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +81/-11, 158 patch lines available.

- `test/registered/kernels/ops/attention/test_inkling2_verify_launch.py` added +44/-0 (44 lines); hunks: -0,0 +1,44; symbols: TestInkling2VerifyLaunch, test_verify_gfx950, test_verify_small_batch_unchanged_on_gfx950, test_verify_other_gpus_stock
- `python/sglang/kernels/ops/attention/inkling2_attn_hip.py` modified +21/-7 (28 lines); hunks: -13,6 +13,7; -491,6 +492,21 @@ def _rel_verify_combine(; symbols: _rel_verify_combine, _verify_launch, rel_verify_attention
- `python/sglang/kernels/ops/attention/inkling2_attn_prologue.py` modified +16/-4 (20 lines); hunks: -5,10 +5,19; -950,7 +959,10 @@ def attention_prologue(; symbols: _prologue_launch, attention_prologue

```diff
diff -- test/registered/kernels/ops/attention/test_inkling2_verify_launch.py
@@ -0,0 +1,44 @@
+"""gfx950 picks the tuned launch for Inkling-2 target verify; other GPUs keep the stock one."""
+import unittest
+from sglang.kernels.ops.attention.inkling2_attn_hip import _verify_launch
+from sglang.kernels.ops.attention.inkling2_attn_prologue import (
+    REL_WORKERS,
+    _prologue_launch,
diff -- python/sglang/kernels/ops/attention/inkling2_attn_hip.py
@@ -13,6 +13,7 @@
+from sglang.srt.utils import is_gfx95_supported
@@ -491,6 +492,21 @@ def _rel_verify_combine(
+def _verify_launch(window, batch, kv_heads, gfx950):
+    """Launch shape of rel_verify_attention: (splits, block_n, split kernel kwargs,
+    combine kernel kwargs)."""
+    # Swept on MI350X (8-token verify, 8k-128k prefixes): long full-attention
diff -- python/sglang/kernels/ops/attention/inkling2_attn_prologue.py
@@ -5,10 +5,19 @@
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
