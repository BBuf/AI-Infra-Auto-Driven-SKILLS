# SGLang Muse Spark Model PR Optimization History

## Vision encoder under language sequence parallelism

[Muse Spark PR #53890](https://github.com/sgl-project/sglang/pull/53890) merged on 2026-11-29 UTC. Reviewed the complete 28-line diff in `models/muse_spark_omni.py` (one file, +6/−4).

During TP4 disaggregated prefill warmup, language sequence parallelism caused the vision patch projection to return 384 local channels for positional embeddings of width 1536. Image and video rows reach the tower replicated. The patch scopes the vision tower, adapter and projection under `with get_forward().scoped(sp_active=False):`; ordinary TP gathers then restore the expected width and the surrounding language context resumes on exit. The existing B300 multimodal PD test with LayerNorm-SP and MMMU-Pro covers the failing startup route. A text-only warmup bypasses the tower. [Current vision caller](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/muse_spark_omni.py#L316-L332) · [Integration test](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/test/registered/e2e/models/test_muse_spark_12_b300_pd.py)

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` | [#44527](https://github.com/sgl-project/sglang/pull/44527), [#44654](https://github.com/sgl-project/sglang/pull/44654), [#44687](https://github.com/sgl-project/sglang/pull/44687), [#44947](https://github.com/sgl-project/sglang/pull/44947), [#45360](https://github.com/sgl-project/sglang/pull/45360), [#45629](https://github.com/sgl-project/sglang/pull/45629), [#45683](https://github.com/sgl-project/sglang/pull/45683), [#45689](https://github.com/sgl-project/sglang/pull/45689), [#47394](https://github.com/sgl-project/sglang/pull/47394), [#47422](https://github.com/sgl-project/sglang/pull/47422), [#47539](https://github.com/sgl-project/sglang/pull/47539), [#48277](https://github.com/sgl-project/sglang/pull/48277), ... (22 total) |
| `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` | [#44654](https://github.com/sgl-project/sglang/pull/44654), [#44712](https://github.com/sgl-project/sglang/pull/44712), [#45111](https://github.com/sgl-project/sglang/pull/45111), [#45311](https://github.com/sgl-project/sglang/pull/45311), [#45513](https://github.com/sgl-project/sglang/pull/45513), [#45749](https://github.com/sgl-project/sglang/pull/45749), [#46005](https://github.com/sgl-project/sglang/pull/46005), [#46388](https://github.com/sgl-project/sglang/pull/46388), [#46506](https://github.com/sgl-project/sglang/pull/46506), [#46547](https://github.com/sgl-project/sglang/pull/46547), [#46807](https://github.com/sgl-project/sglang/pull/46807), [#46948](https://github.com/sgl-project/sglang/pull/46948), ... (36 total) |
| `docs/src/snippets/configs/meta-models/muse-spark.jsx` | [#44527](https://github.com/sgl-project/sglang/pull/44527), [#45360](https://github.com/sgl-project/sglang/pull/45360), [#45422](https://github.com/sgl-project/sglang/pull/45422), [#45429](https://github.com/sgl-project/sglang/pull/45429), [#45683](https://github.com/sgl-project/sglang/pull/45683), [#47539](https://github.com/sgl-project/sglang/pull/47539), [#48277](https://github.com/sgl-project/sglang/pull/48277), [#50671](https://github.com/sgl-project/sglang/pull/50671), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/kernels/jit/csrc/muse_spark/THIRD_PARTY_NOTICES` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` | [#44665](https://github.com/sgl-project/sglang/pull/44665), [#47300](https://github.com/sgl-project/sglang/pull/47300), [#49365](https://github.com/sgl-project/sglang/pull/49365), [#50764](https://github.com/sgl-project/sglang/pull/50764) |
| `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` | [#44665](https://github.com/sgl-project/sglang/pull/44665), [#47300](https://github.com/sgl-project/sglang/pull/47300), [#49365](https://github.com/sgl-project/sglang/pull/49365), [#50764](https://github.com/sgl-project/sglang/pull/50764), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/jit/csrc/muse_spark/extend_attention.cuh` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/jit/csrc/muse_spark/moe_w4a16.cuh` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/jit/csrc/muse_spark/moe_w4a16_big.cuh` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` | [#44554](https://github.com/sgl-project/sglang/pull/44554), [#44665](https://github.com/sgl-project/sglang/pull/44665) |
| `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` | [#44665](https://github.com/sgl-project/sglang/pull/44665), [#47300](https://github.com/sgl-project/sglang/pull/47300), [#48942](https://github.com/sgl-project/sglang/pull/48942), [#50828](https://github.com/sgl-project/sglang/pull/50828) |
| `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` | [#44665](https://github.com/sgl-project/sglang/pull/44665), [#48638](https://github.com/sgl-project/sglang/pull/48638), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/jit/csrc/muse_spark/ptx.cuh` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh` | [#44665](https://github.com/sgl-project/sglang/pull/44665), [#45112](https://github.com/sgl-project/sglang/pull/45112), [#47300](https://github.com/sgl-project/sglang/pull/47300) |
| `python/sglang/kernels/jit/csrc/muse_spark/verify_attention.cuh` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/jit/muse_spark_cuda.py` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/ops/attention/muse_spark_extend_sm90.py` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#47371](https://github.com/sgl-project/sglang/pull/47371), [#53186](https://github.com/sgl-project/sglang/pull/53186) |
| `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store_helion.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112) |
| `python/sglang/kernels/ops/attention/muse_spark_verify_sm90.py` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#47129](https://github.com/sgl-project/sglang/pull/47129), [#47782](https://github.com/sgl-project/sglang/pull/47782), [#49365](https://github.com/sgl-project/sglang/pull/49365), [#49382](https://github.com/sgl-project/sglang/pull/49382), [#52182](https://github.com/sgl-project/sglang/pull/52182), [#54533](https://github.com/sgl-project/sglang/pull/54533) |
| `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#47782](https://github.com/sgl-project/sglang/pull/47782), [#49365](https://github.com/sgl-project/sglang/pull/49365), [#49382](https://github.com/sgl-project/sglang/pull/49382), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#46724](https://github.com/sgl-project/sglang/pull/46724) |
| `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#46724](https://github.com/sgl-project/sglang/pull/46724), [#47782](https://github.com/sgl-project/sglang/pull/47782), [#49365](https://github.com/sgl-project/sglang/pull/49365) |
| `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_helion.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112) |
| `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` | [#45508](https://github.com/sgl-project/sglang/pull/45508), [#47782](https://github.com/sgl-project/sglang/pull/47782) |
| `python/sglang/kernels/ops/layernorm/_muse_spark_tuning.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#47371](https://github.com/sgl-project/sglang/pull/47371) |
| `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#47371](https://github.com/sgl-project/sglang/pull/47371) |
| `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_helion.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112) |
| `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#50828](https://github.com/sgl-project/sglang/pull/50828) |
| `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#47371](https://github.com/sgl-project/sglang/pull/47371) |
| `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual_jit.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#47782](https://github.com/sgl-project/sglang/pull/47782), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py` | [#44554](https://github.com/sgl-project/sglang/pull/44554), [#45112](https://github.com/sgl-project/sglang/pull/45112) |
| `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant_helion.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112) |
| `python/sglang/kernels/ops/moe/muse_spark_nvfp4_w4a16_moe.py` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#45462](https://github.com/sgl-project/sglang/pull/45462), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/kernels/ops/moe/muse_spark_routing.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#47371](https://github.com/sgl-project/sglang/pull/47371), [#47641](https://github.com/sgl-project/sglang/pull/47641), [#48366](https://github.com/sgl-project/sglang/pull/48366), [#51116](https://github.com/sgl-project/sglang/pull/51116) |
| `python/sglang/srt/arg_groups/muse_spark_hook.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666), [#45683](https://github.com/sgl-project/sglang/pull/45683), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#48758](https://github.com/sgl-project/sglang/pull/48758), [#49216](https://github.com/sgl-project/sglang/pull/49216), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/srt/configs/muse_spark.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666) |
| `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#46724](https://github.com/sgl-project/sglang/pull/46724), [#49365](https://github.com/sgl-project/sglang/pull/49365), [#49382](https://github.com/sgl-project/sglang/pull/49382) |
| `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` | [#45112](https://github.com/sgl-project/sglang/pull/45112), [#49382](https://github.com/sgl-project/sglang/pull/49382) |
| `python/sglang/srt/layers/muse_spark/__init__.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666) |
| `python/sglang/srt/layers/muse_spark/fused/glue.py` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/srt/layers/muse_spark/muse_spark_audio.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666) |
| `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666), [#44993](https://github.com/sgl-project/sglang/pull/44993), [#45112](https://github.com/sgl-project/sglang/pull/45112), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#50065](https://github.com/sgl-project/sglang/pull/50065), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/srt/layers/muse_spark/muse_spark_dynamic_guests.py` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` | [#44554](https://github.com/sgl-project/sglang/pull/44554), [#44666](https://github.com/sgl-project/sglang/pull/44666), [#44993](https://github.com/sgl-project/sglang/pull/44993), [#44994](https://github.com/sgl-project/sglang/pull/44994), [#45112](https://github.com/sgl-project/sglang/pull/45112), [#45462](https://github.com/sgl-project/sglang/pull/45462), [#45520](https://github.com/sgl-project/sglang/pull/45520), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#50065](https://github.com/sgl-project/sglang/pull/50065), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/srt/layers/muse_spark/muse_spark_int4_moe.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666) |
| `python/sglang/srt/layers/muse_spark/muse_spark_layers.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666), [#52182](https://github.com/sgl-project/sglang/pull/52182), [#54331](https://github.com/sgl-project/sglang/pull/54331) |
| `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666), [#45637](https://github.com/sgl-project/sglang/pull/45637) |
| `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666), [#48781](https://github.com/sgl-project/sglang/pull/48781) |
| `python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666), [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/srt/layers/muse_spark/muse_spark_sp_experts.py` | [#52182](https://github.com/sgl-project/sglang/pull/52182) |
| `python/sglang/srt/models/muse_spark.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666), [#45112](https://github.com/sgl-project/sglang/pull/45112), [#45356](https://github.com/sgl-project/sglang/pull/45356), [#45508](https://github.com/sgl-project/sglang/pull/45508), [#45631](https://github.com/sgl-project/sglang/pull/45631), [#46990](https://github.com/sgl-project/sglang/pull/46990), [#47129](https://github.com/sgl-project/sglang/pull/47129), [#47371](https://github.com/sgl-project/sglang/pull/47371), [#48366](https://github.com/sgl-project/sglang/pull/48366), [#48399](https://github.com/sgl-project/sglang/pull/48399), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#48947](https://github.com/sgl-project/sglang/pull/48947), ... (18 total) |
| `python/sglang/srt/models/muse_spark_omni.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666), [#47371](https://github.com/sgl-project/sglang/pull/47371), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#48087](https://github.com/sgl-project/sglang/pull/48087), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#52182](https://github.com/sgl-project/sglang/pull/52182), [#53890](https://github.com/sgl-project/sglang/pull/53890) |
| `python/sglang/srt/multimodal/processors/muse_spark_omni.py` | [#44666](https://github.com/sgl-project/sglang/pull/44666), [#47120](https://github.com/sgl-project/sglang/pull/47120), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#48758](https://github.com/sgl-project/sglang/pull/48758), [#51074](https://github.com/sgl-project/sglang/pull/51074), [#54331](https://github.com/sgl-project/sglang/pull/54331), [#55538](https://github.com/sgl-project/sglang/pull/55538) |
| `python/sglang/srt/rocm_muse_spark/__init__.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371) |
| `python/sglang/srt/rocm_muse_spark/attention_kv_write.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#49704](https://github.com/sgl-project/sglang/pull/49704) |
| `python/sglang/srt/rocm_muse_spark/base_fused_op.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#51116](https://github.com/sgl-project/sglang/pull/51116) |
| `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv` | [#50707](https://github.com/sgl-project/sglang/pull/50707) |
| `python/sglang/srt/rocm_muse_spark/expert_placement.py` | [#50707](https://github.com/sgl-project/sglang/pull/50707) |
| `python/sglang/srt/rocm_muse_spark/fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371) |
| `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#49704](https://github.com/sgl-project/sglang/pull/49704) |
| `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#49704](https://github.com/sgl-project/sglang/pull/49704) |
| `python/sglang/srt/rocm_muse_spark/fp4_moe.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371) |
| `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#51074](https://github.com/sgl-project/sglang/pull/51074), [#51116](https://github.com/sgl-project/sglang/pull/51116) |
| `python/sglang/srt/rocm_muse_spark/fused_norm_gate.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#50707](https://github.com/sgl-project/sglang/pull/50707) |
| `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#50354](https://github.com/sgl-project/sglang/pull/50354) |
| `python/sglang/srt/rocm_muse_spark/fused_op_tuning.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#50707](https://github.com/sgl-project/sglang/pull/50707) |
| `python/sglang/srt/rocm_muse_spark/fused_post_expert_norm_weighted_sum_trtllm.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371) |
| `python/sglang/srt/rocm_muse_spark/layers.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#54331](https://github.com/sgl-project/sglang/pull/54331) |
| `python/sglang/srt/rocm_muse_spark/model.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#49704](https://github.com/sgl-project/sglang/pull/49704), [#50354](https://github.com/sgl-project/sglang/pull/50354), [#50707](https://github.com/sgl-project/sglang/pull/50707), [#52743](https://github.com/sgl-project/sglang/pull/52743), [#56102](https://github.com/sgl-project/sglang/pull/56102) |
| `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#49704](https://github.com/sgl-project/sglang/pull/49704), [#54921](https://github.com/sgl-project/sglang/pull/54921), [#55133](https://github.com/sgl-project/sglang/pull/55133) |
| `python/sglang/srt/rocm_muse_spark/muse_moe_triton.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#50707](https://github.com/sgl-project/sglang/pull/50707) |
| `python/sglang/srt/rocm_muse_spark/muse_qk_norm.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#50707](https://github.com/sgl-project/sglang/pull/50707) |
| `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371), [#49704](https://github.com/sgl-project/sglang/pull/49704), [#50707](https://github.com/sgl-project/sglang/pull/50707) |
| `python/sglang/srt/rocm_muse_spark/nvfp4_moe.py` | [#47371](https://github.com/sgl-project/sglang/pull/47371) |
| ... | 22 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2) on 2026-12-12
- Git-traced PRs: 121
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 121
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-15 | [#44527](https://github.com/sgl-project/sglang/pull/44527) | merged | [Cookbook] Add cookbook for muse spark open | `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-16 | [#44654](https://github.com/sgl-project/sglang/pull/44654) | merged | [Doc] cookbook: Add SemiAnalysis AgentX launches to Muse Spark Open, refresh DeepSeek-V4.1-Flash | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-16 | [#44687](https://github.com/sgl-project/sglang/pull/44687) | merged | [Doc] cookbook: Add Muse Spark Open SWA ratio calculator | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-16 | [#44712](https://github.com/sgl-project/sglang/pull/44712) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches for Qwen3.5 and DeepSeek-V4.1-Flash GB300 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-16 | [#44665](https://github.com/sgl-project/sglang/pull/44665) | merged | [Feat] kernels: Add muse spark operators and collective GEMM (2/5) | `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` |
| 2026-10-18 | [#44947](https://github.com/sgl-project/sglang/pull/44947) | merged | Revert "[Doc] cookbook: Add Muse Spark Open SWA ratio calculator" | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-18 | [#44666](https://github.com/sgl-project/sglang/pull/44666) | merged | [Feat] srt: Add muse spark runtime, multimodal support and tests (3/5) | `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` |
| 2026-10-19 | [#45111](https://github.com/sgl-project/sglang/pull/45111) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches with twelve open InferenceX PRs | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-19 | [#44975](https://github.com/sgl-project/sglang/pull/44975) | merged | [CI] tests: Re-enable muse spark B300 PD coverage | `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` |
| 2026-10-20 | [#45112](https://github.com/sgl-project/sglang/pull/45112) | merged | [Refactor] kernels: Regroup operators by computation and dissolve ops/muse_spark | `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`, `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py`, `python/sglang/srt/models/muse_spark.py` |
| 2026-10-20 | [#45311](https://github.com/sgl-project/sglang/pull/45311) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches with five open InferenceX PRs | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-20 | [#45356](https://github.com/sgl-project/sglang/pull/45356) | merged | [Fix] muse_spark: support unified KV memory with TRT-LLM | `test/registered/e2e/models/test_muse_spark_unified_memory.py`, `python/sglang/srt/models/muse_spark.py` |
| 2026-10-20 | [#45428](https://github.com/sgl-project/sglang/pull/45428) | merged | [CI] muse_spark: Use complete local checkpoints in model tests | `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`, `python/sglang/test/muse_spark_utils.py` |
| 2026-10-20 | [#45454](https://github.com/sgl-project/sglang/pull/45454) | merged | [CI] muse_spark: Move unified memory test to B300 | `test/registered/e2e/models/test_muse_spark_unified_memory.py` |
| 2026-10-20 | [#44993](https://github.com/sgl-project/sglang/pull/44993) | merged | [Refactor] moe: Derive layer contracts from the selected quant method | `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` |
| 2026-10-20 | [#44994](https://github.com/sgl-project/sglang/pull/44994) | merged | [Refactor] moe: Derive routing inputs from the layer and active forward | `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` |
| 2026-10-21 | [#45513](https://github.com/sgl-project/sglang/pull/45513) | merged | [Doc] cookbook: Add GLM-5.3 AgentX section and refresh with eight open InferenceX PRs | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-22 | [#45629](https://github.com/sgl-project/sglang/pull/45629) | merged | [Doc] cookbook: Add Muse Spark Open GB300 Dynamo + SGLang deployments measured with AA AgentPerf | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-22 | [#45631](https://github.com/sgl-project/sglang/pull/45631) | merged | [Perf] logits: Write lm_head logits straight into the fp32 logits buffer | `python/sglang/srt/models/muse_spark.py` |
| 2026-10-22 | [#45689](https://github.com/sgl-project/sglang/pull/45689) | merged | [Doc] [AMD] cookbook: Add Muse Spark Open MI355X AgentX recipe | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-22 | [#45749](https://github.com/sgl-project/sglang/pull/45749) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches with five open InferenceX PRs | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-22 | [#45422](https://github.com/sgl-project/sglang/pull/45422) | merged | [Fix] [KDA] cookbook: add MoE runner backend to Muse Spark BF16 recipes | `docs/src/snippets/configs/meta-models/muse-spark.jsx` |
| 2026-10-22 | [#45429](https://github.com/sgl-project/sglang/pull/45429) | merged | [Perf] [KDA] cookbook: enable custom all-reduce for GB300 BF16 Muse Spark | `docs/src/snippets/configs/meta-models/muse-spark.jsx` |
| 2026-10-22 | [#45508](https://github.com/sgl-project/sglang/pull/45508) | merged | [Perf] [KDA] muse_spark: Run the one-token router GEMV on CuTe DSL | `python/sglang/srt/models/muse_spark.py`, `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py`, `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` |
| 2026-10-22 | [#45637](https://github.com/sgl-project/sglang/pull/45637) | merged | [Perf] [KDA] muse_spark: use BLOCK_M 240 for BF16 MegaMoE prefill shards | `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py` |
| 2026-10-22 | [#45845](https://github.com/sgl-project/sglang/pull/45845) | merged | [Fix] CI: add missing entry point to Muse Spark router test | `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` |
| 2026-10-23 | [#45700](https://github.com/sgl-project/sglang/pull/45700) | merged | [Feat] HiCache: Support fused DFLASH KV in unified hybrid SWA pools | `test/registered/e2e/models/test_muse_spark_unified_memory.py`, `python/sglang/srt/mem_cache/kv_cache_configurator.py`, `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` |
| 2026-10-23 | [#44554](https://github.com/sgl-project/sglang/pull/44554) | merged | [Perf] [NVIDIA] muse-spark-open: Fuse pre-expert RMSNorm with static-scale NVFP4 quantization | `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh`, `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py` |
| 2026-10-23 | [#46005](https://github.com/sgl-project/sglang/pull/46005) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches with seven open InferenceX PRs | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-23 | [#45462](https://github.com/sgl-project/sglang/pull/45462) | merged | [Perf] moe: Preserve Marlin workspace and route-count budgets | `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`, `python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py` |
| 2026-10-25 | [#46388](https://github.com/sgl-project/sglang/pull/46388) | merged | [Refactor] linker: Use dedicated configuration throughout linker setup | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`, `python/sglang/srt/mem_cache/unified_cache/linker_factory.py`, `python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py` |
| 2026-10-26 | [#46506](https://github.com/sgl-project/sglang/pull/46506) | merged | [Doc] cookbook: Add MiniMax-M3.1-Flash AgentX launches and refresh with nine InferenceX PRs | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-26 | [#46547](https://github.com/sgl-project/sglang/pull/46547) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches with MiniMax-M3.1-Flash B200 / GB200 HiCache points | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-27 | [#46807](https://github.com/sgl-project/sglang/pull/46807) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches with DeepSeek-V4 B200 DSpark6 disagg and Muse Spark GB300 points | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-28 | [#46948](https://github.com/sgl-project/sglang/pull/46948) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 67de4b34 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-28 | [#47027](https://github.com/sgl-project/sglang/pull/47027) | merged | [Doc] cookbook: Drop purged SemiAnalysis AgentX runs and refresh to InferenceX main 253c38bf | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-28 | [#46990](https://github.com/sgl-project/sglang/pull/46990) | merged | [Refactor] attention: Use typed KV views and shared layer routing | `python/sglang/srt/models/muse_spark.py` |
| 2026-10-29 | [#47214](https://github.com/sgl-project/sglang/pull/47214) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 70a76017 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-30 | [#47300](https://github.com/sgl-project/sglang/pull/47300) | merged | [Fix] TensorMatcher: keep symbol device/dtype options; use kDLGPU aliases | `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` |
| 2026-10-30 | [#47394](https://github.com/sgl-project/sglang/pull/47394) | merged | [Doc] [AMD] cookbook: Update Muse Spark Open MI355X AgentX recipe to the 1027 image | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-30 | [#47422](https://github.com/sgl-project/sglang/pull/47422) | merged | [Doc] [AMD] cookbook: Update muse-spark recipe 1030 | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-30 | [#47464](https://github.com/sgl-project/sglang/pull/47464) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main ea8b3439 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-10-30 | [#47539](https://github.com/sgl-project/sglang/pull/47539) | merged | [Doc] cookbook: Use latest image for Muse Spark Open deployment | `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-30 | [#45360](https://github.com/sgl-project/sglang/pull/45360) | merged | [Doc] cookbook: add Muse Spark unified memory control | `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-30 | [#45683](https://github.com/sgl-project/sglang/pull/45683) | merged | [Feat] muse-spark: Infer hardware launch defaults and simplify cookbook recipes | `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `python/sglang/srt/arg_groups/muse_spark_hook.py`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-10-31 | [#46724](https://github.com/sgl-project/sglang/pull/46724) | merged | [Perf] [NVIDIA] muse-spark-open: Fuse MoE finalize with the 2shot_push all-reduce | `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py` |
| 2026-11-01 | [#47619](https://github.com/sgl-project/sglang/pull/47619) | merged | [CI] ci: Re-tier CUDA tests across base, extra, nightly, and weekly by importance | `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py` |
| 2026-11-02 | [#47782](https://github.com/sgl-project/sglang/pull/47782) | merged | [Refactor] kernels: Centralize GPU architecture queries in sglang.kernels.arch | `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` |
| 2026-11-02 | [#47731](https://github.com/sgl-project/sglang/pull/47731) | merged | [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler | `python/sglang/srt/models/muse_spark_omni.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/arg_groups/muse_spark_hook.py` |
| 2026-11-03 | [#47929](https://github.com/sgl-project/sglang/pull/47929) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main c5e8b9b3 and revert #47560 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-03 | [#48087](https://github.com/sgl-project/sglang/pull/48087) | merged | [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch | `python/sglang/srt/models/muse_spark_omni.py` |
| 2026-11-03 | [#47641](https://github.com/sgl-project/sglang/pull/47641) | merged | [Perf] [NVIDIA] moe: One-warp-per-token CUDA MoE router for sigmoid, sqrtsoftplus and softmax routing | `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py` |
| 2026-11-04 | [#48392](https://github.com/sgl-project/sglang/pull/48392) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 57116fff | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-04 | [#47120](https://github.com/sgl-project/sglang/pull/47120) | merged | [Fix] multimodal: Preserve strong identities across VLM caches | `python/sglang/srt/multimodal/processors/muse_spark_omni.py` |
| 2026-11-05 | [#48053](https://github.com/sgl-project/sglang/pull/48053) | merged | [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small | `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py`, `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`, `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` |
| 2026-11-05 | [#48634](https://github.com/sgl-project/sglang/pull/48634) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 2ad2c9f9 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-05 | [#48277](https://github.com/sgl-project/sglang/pull/48277) | merged | [Doc] cookbook: Add TPU v7 to Muse Spark Open | `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-11-06 | [#48366](https://github.com/sgl-project/sglang/pull/48366) | merged | [Refactor] kernels/diffusion/tests: Prune new dead code and make silently skipped tests run | `python/sglang/srt/models/muse_spark.py`, `python/sglang/kernels/ops/moe/muse_spark_routing.py` |
| 2026-11-06 | [#48758](https://github.com/sgl-project/sglang/pull/48758) | merged | [Refactor] utils: Move domain-dependent modules out of `srt.utils` | `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/arg_groups/muse_spark_hook.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` |
| 2026-11-06 | [#48857](https://github.com/sgl-project/sglang/pull/48857) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main ce35bc93 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-06 | [#48399](https://github.com/sgl-project/sglang/pull/48399) | merged | [Refactor] env: Dispatch on the GPU architecture instead of env vars that restate it | `python/sglang/srt/models/muse_spark.py`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-11-07 | [#47129](https://github.com/sgl-project/sglang/pull/47129) | merged | [Perf] [NVIDIA] muse-spark: Bound B200 projection dispatch and allocator compilation | `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`, `python/sglang/srt/models/muse_spark.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` |
| 2026-11-07 | [#48638](https://github.com/sgl-project/sglang/pull/48638) | merged | [Perf] [NVIDIA] moe: Add an opt-in persistent MXFP4 decode MoE kernel for Kimi-K3.1 | `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` |
| 2026-11-07 | [#49087](https://github.com/sgl-project/sglang/pull/49087) | merged | [Doc] [AMD] cookbook: Update Muse Spark Open MI355X AgentX recipe to the 1106 image | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-11-09 | [#49260](https://github.com/sgl-project/sglang/pull/49260) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 0d7f94e7 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-09 | [#48942](https://github.com/sgl-project/sglang/pull/48942) | merged | [Refactor] jit: Unify FP32 activation functions in sgl_kernel/activation.cuh | `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` |
| 2026-11-10 | [#47371](https://github.com/sgl-project/sglang/pull/47371) | merged | [Feat] [AMD] muse-spark: Add the ROCm day0 implementation | `python/sglang/srt/models/muse_spark_omni.py`, `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/rocm_muse_spark/model.py` |
| 2026-11-11 | [#49365](https://github.com/sgl-project/sglang/pull/49365) | merged | [Refactor] custom-ar-v2: Single-word push epoch and consume-style pull semaphores | `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`, `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`, `python/sglang/srt/models/muse_spark.py` |
| 2026-11-11 | [#49787](https://github.com/sgl-project/sglang/pull/49787) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main a0f8080c | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-12 | [#49704](https://github.com/sgl-project/sglang/pull/49704) | merged | [Perf] [AMD] muse-spark: Prefill and decode optimization | `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py`, `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip`, `python/sglang/srt/rocm_muse_spark/router_pooler.py` |
| 2026-11-12 | [#48947](https://github.com/sgl-project/sglang/pull/48947) | merged | [Perf] layernorm_sp: Add --layernorm-sp-min-tokens to run small extend passes replicated | `python/sglang/srt/models/muse_spark.py` |
| 2026-11-12 | [#50081](https://github.com/sgl-project/sglang/pull/50081) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main f4c7f821 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-13 | [#50289](https://github.com/sgl-project/sglang/pull/50289) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 8f29d8dc | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-13 | [#49382](https://github.com/sgl-project/sglang/pull/49382) | merged | [Refactor] custom-ar-v2: Share one symmetric workspace per group | `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`, `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py`, `python/sglang/srt/models/muse_spark.py` |
| 2026-11-14 | [#50510](https://github.com/sgl-project/sglang/pull/50510) | merged | [CI] disaggregation: Drop sglang-router from CUDA CI and the NPU PD tests | `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` |
| 2026-11-16 | [#50671](https://github.com/sgl-project/sglang/pull/50671) | merged | [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router | `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-11-16 | [#50766](https://github.com/sgl-project/sglang/pull/50766) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 8ab57a81 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-17 | [#50764](https://github.com/sgl-project/sglang/pull/50764) | merged | [Refactor] comm: Route the remaining inline Lamport markers through LamportTrait | `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` |
| 2026-11-17 | [#50747](https://github.com/sgl-project/sglang/pull/50747) | merged | [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX Muse Spark Open MXFP4 DFlash2 curve on MI35x | `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` |
| 2026-11-17 | [#50874](https://github.com/sgl-project/sglang/pull/50874) | merged | [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check | `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py`, `.github/workflows/pr-test-multimodal-gen.yml` |
| 2026-11-18 | [#51116](https://github.com/sgl-project/sglang/pull/51116) | merged | [Refactor] muse-spark: Delete unreachable kernels and dispatch modes | `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`, `python/sglang/srt/rocm_muse_spark/base_fused_op.py` |
| 2026-11-18 | [#49749](https://github.com/sgl-project/sglang/pull/49749) | merged | [CI] [AMD] muse-spark: Add a MI35x nightly MMMU accuracy gate | `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py` |
| 2026-11-18 | [#51074](https://github.com/sgl-project/sglang/pull/51074) | merged | [Refactor] server_args: Remove deprecated flags, choice values and environment variables | `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-11-18 | [#50707](https://github.com/sgl-project/sglang/pull/50707) | merged | [Feat] [AMD] muse-spark: Add gfx1250 support | `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv`, `python/sglang/srt/rocm_muse_spark/sequence_parallel.py`, `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json`, `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json` |
| 2026-11-19 | [#51504](https://github.com/sgl-project/sglang/pull/51504) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main df623226 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-20 | [#49216](https://github.com/sgl-project/sglang/pull/49216) | merged | [Fix] muse-spark: Honor decrypted config in architecture probe | `python/sglang/srt/arg_groups/muse_spark_hook.py` |
| 2026-11-20 | [#50354](https://github.com/sgl-project/sglang/pull/50354) | merged | [Feat] [AMD] tlx: Add the vendored gfx950 TLX GEMM and Muse MoE kernels on stock Triton via uTLX | `python/sglang/srt/rocm_muse_spark/model.py`, `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py` |
| 2026-11-24 | [#50065](https://github.com/sgl-project/sglang/pull/50065) | merged | [Feat] muse_spark: Support expert TP (`--ep-size 1`) for NVFP4 checkpoints | `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` |
| 2026-11-24 | [#52550](https://github.com/sgl-project/sglang/pull/52550) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 1f8cf90a | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-25 | [#53052](https://github.com/sgl-project/sglang/pull/53052) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main ad39ddd2 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-25 | [#51760](https://github.com/sgl-project/sglang/pull/51760) | merged | [Doc] [AMD] cookbook: Muse Spark Open MI355X HiCache frees out-of-window SWA slots | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-11-26 | [#53390](https://github.com/sgl-project/sglang/pull/53390) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 90afb027 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-27 | [#51524](https://github.com/sgl-project/sglang/pull/51524) | merged | [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does | `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` |
| 2026-11-28 | [#52743](https://github.com/sgl-project/sglang/pull/52743) | merged | [Feat] [AMD] kernels: Add a TLX kernel backend and move the TLX kernels into their operator groups | `python/sglang/srt/rocm_muse_spark/model.py` |
| 2026-11-29 | [#45520](https://github.com/sgl-project/sglang/pull/45520) | merged | [Fix] [NVIDIA] modelopt-nvfp4: Resolve the MoE runner once per layer, on the worker's GPU | `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` |
| 2026-11-29 | [#53890](https://github.com/sgl-project/sglang/pull/53890) | merged | [Fix] muse-spark: Isolate vision encoding from language sequence parallelism | `python/sglang/srt/models/muse_spark_omni.py` |
| 2026-11-30 | [#53988](https://github.com/sgl-project/sglang/pull/53988) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main a76d56f2 | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-11-30 | [#54054](https://github.com/sgl-project/sglang/pull/54054) | merged | [Doc] cookbook: Render AgentX sidecar-mode launches with their pinned srt-slurm | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-12-02 | [#53186](https://github.com/sgl-project/sglang/pull/53186) | merged | [Perf] [NVIDIA] mem_cache: Support the HND KV layout in the MHA KV writers and HiCache | `python/sglang/srt/models/muse_spark.py`, `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-12-02 | [#50244](https://github.com/sgl-project/sglang/pull/50244) | merged | [Perf] DFLASH: Verify top-k sampled batches on the all-gathered top-k support (opt-in) | `test/registered/e2e/models/test_muse_spark_unified_memory.py`, `python/sglang/kernels/ops/speculative/dflash_sparse_verify.py`, `python/sglang/srt/speculative/dflash_sparse_verify.py` |
| 2026-12-02 | [#50828](https://github.com/sgl-project/sglang/pull/50828) | merged | [Refactor] jit: Share quant helpers, drop dead code, specialize JIT modules and move host checks to TensorMatcher | `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`, `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py`, `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` |
| 2026-12-03 | [#52182](https://github.com/sgl-project/sglang/pull/52182) | merged | [Perf] [NVIDIA] muse-spark: Add a Hopper (H200) serving path with W4A16 MoE, fused attention and prefill SP | `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/layers/muse_spark/muse_spark_sp_experts.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` |
| 2026-12-03 | [#55065](https://github.com/sgl-project/sglang/pull/55065) | merged | [Doc] cookbook: Add GLM-5.3-Flash AgentX launches and refresh SemiAnalysis AgentX lanes | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-12-03 | [#54331](https://github.com/sgl-project/sglang/pull/54331) | merged | [Refactor] cleanup: Remove dead code left by recent refactors, with no behavior change | `python/sglang/srt/layers/muse_spark/muse_spark_layers.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/layers.py` |
| 2026-12-04 | [#55336](https://github.com/sgl-project/sglang/pull/55336) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3 H200, DSV4.1 B300, Kimi-K3.1-Pro GB300) | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` |
| 2026-12-07 | [#54533](https://github.com/sgl-project/sglang/pull/54533) | merged | [Perf] dflash: Optimize the DFlash draft step by fusing small kernels | `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`, `python/sglang/srt/models/muse_spark.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` |
| 2026-12-08 | [#56104](https://github.com/sgl-project/sglang/pull/56104) | merged | [Doc] [AMD] cookbook: Update Muse Spark Open MI355X AgentX recipe to the 1205 image | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` |
| 2026-12-08 | [#56102](https://github.com/sgl-project/sglang/pull/56102) | merged | [Chore] srt: Remove unread module variables and fix test patches that reach nothing | `python/sglang/srt/rocm_muse_spark/model.py` |
| 2026-12-08 | [#54921](https://github.com/sgl-project/sglang/pull/54921) | merged | [Perf] [AMD] muse-spark/moe: Pick faster routed-expert MoE tiles for EP4 verify and BF16 prefill on gfx950 (Hyperloom) | `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` |
| 2026-12-08 | [#56356](https://github.com/sgl-project/sglang/pull/56356) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 RTX PRO 6000, GLM-5.3 B300 / H200) | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-12-08 | [#55538](https://github.com/sgl-project/sglang/pull/55538) | merged | [Perf] multimodal: Cast pixel values to the model dtype before transport | `python/sglang/srt/multimodal/processors/muse_spark_omni.py` |
| 2026-12-09 | [#55133](https://github.com/sgl-project/sglang/pull/55133) | merged | [Perf] [AMD] muse-spark: Use the BM32 BN64 verify tile for the BF16 MoE layers up to 320 rows | `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` |
| 2026-12-09 | [#56672](https://github.com/sgl-project/sglang/pull/56672) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 H200 concurrency points, Muse Spark GB300 on main) | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |
| 2026-12-10 | [#56564](https://github.com/sgl-project/sglang/pull/56564) | merged | [Fix] [AMD] muse-spark: Serve Muse Spark on MI455X (gfx1250) without launch-script environment | `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/environ.py` |
| 2026-12-11 | [#57025](https://github.com/sgl-project/sglang/pull/57025) | merged | [CI] [AMD] agentx: Sync nightly recipes with InferenceX main | `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` |
| 2026-12-11 | [#57304](https://github.com/sgl-project/sglang/pull/57304) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3-Flash GB300 megakernel, MiniMax-M3.1-Flash GB300 Dynamo, Qwen3.8 B200 Dynamo agg) | `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` |

## Per-PR Diff Audit Cards

### PR #44527 - [Cookbook] Add cookbook for muse spark open

- Link: https://github.com/sgl-project/sglang/pull/44527
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`; associated commits `a8aaf95b58e0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +1206/-20, 1411 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-spark.jsx` added +620/-0 (620 lines); hunks: -0,0 +1,620; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` added +482/-0 (482 lines); hunks: -0,0 +1,482.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` added +620/-0 (620 lines); hunks: -0,0 +1,620
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` added +482/-0 (482 lines); hunks: -0,0 +1,482
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -0,0 +1,620 @@
+// Muse Spark Open Deployment recipes preserve the original default commands.
+// Deployment selects hardware, quantization, and strategy; further tuning lives
+// in Playground. NVIDIA uses FA4, MI355X uses Triton for DFlash draft attention.
+// Xeon keeps its CPU-engine INT4 recipe. H200 runs NVFP4 on one node with
+// Marlin W4A16 experts and BF16 at TP16 across two nodes; it has no
+// SP/MegaMoE (SM100-only kernels).
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -0,0 +1,482 @@
+---
+title: Muse Spark Open
+description: "Deploy Muse Spark Open with SGLang — launch recipes, feature compatibility, and tuning notes for GB300, B300, B200, H200, MI355X, Intel Xeon"
+tag: NEW
+---
+## Deployment
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` added +620/-0; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` added +482/-0
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #44654 - [Doc] cookbook: Add SemiAnalysis AgentX launches to Muse Spark Open, refresh DeepSeek-V4.1-Flash

- Link: https://github.com/sgl-project/sglang/pull/44654
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `fd4b75c69600`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +3411/-490, 4777 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` added +1584/-0 (1584 lines); hunks: -0,0 +1,1584; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +14/-1 (15 lines); hunks: -25,7 +25,7 @@ Choose your **Hardware Platform**, **Strategy**, and **Quantiz...; -35,6 +35,19 @@ import { Playground } from "/src/snippets/_playground.jsx";.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` added +1584/-0 (1584 lines); hunks: -0,0 +1,1584
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +14/-1 (15 lines); hunks: -25,7 +25,7 @@ Choose your **Hardware Platform**, **Strategy**, and **Quantiz...; -35,6 +35,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -0,0 +1,1584 @@
+// GENERATED by the sa-infx-cookbook sync scripts — do not edit by hand.
+// Launch commands mirrored from SemiAnalysis InferenceX AgentX submissions
+// (SemiAnalysisAI/InferenceX main@c08eb51d3bd5 plus open PRs #4094, #4111, #4112, #4141, #4146), with SA-specific settings removed.
+export const agentx = {
+ "model": "Muse Spark Open",
+ "generatedOn": "2026-10-15",
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -25,7 +25,7 @@ Choose your **Hardware Platform**, **Strategy**, and **Quantization** below. The
-<Deployment config={config} />
+<Deployment config={config} agenticLink="agentic-long-context-deployment" />
@@ -35,6 +35,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
+## Agentic Long-Context Deployment
+Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends
+- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind `sglang_rou
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` added +1584/-0; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +14/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #44687 - [Doc] cookbook: Add Muse Spark Open SWA ratio calculator

- Link: https://github.com/sgl-project/sglang/pull/44687
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `dfc89580f122`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +233/-0, 243 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +29/-0 (29 lines); hunks: -27,6 +27,35 @@ import { config } from "/src/snippets/configs/meta-models/mus....
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +29/-0 (29 lines); hunks: -27,6 +27,35 @@ import { config } from "/src/snippets/configs/meta-models/mus...
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -27,6 +27,35 @@ import { config } from "/src/snippets/configs/meta-models/muse-spark.jsx";
+### SWA ratio calculator
+Enter the total **input + output tokens per request** to estimate `--swa-full-tokens-ratio` for Muse Spark Open's 2,048-token sliding window. Copy the flag into your launch comman
+import { museSparkSwaRatio } from "/src/snippets/_muse_spark_swa_ratio.jsx";
+import { MuseSparkSwaRatioCalculator } from "/src/snippets/_muse_spark_swa_ratio_calculator.jsx";
+<MuseSparkSwaRatioCalculator calculator={museSparkSwaRatio} />
+This is a **steady-state capacity estimate** for equal-length requests. Prefill peaks, page rounding, speculative decoding, and retained prefix caches can require additional capac
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +29/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #44712 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches for Qwen3.5 and DeepSeek-V4.1-Flash GB300

- Link: https://github.com/sgl-project/sglang/pull/44712
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `5e240a200dd0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +827/-1423, 3401 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +127/-139 (266 lines); hunks: -1,37 +1,22; -145,8 +130,10 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +127/-139 (266 lines); hunks: -1,37 +1,22; -145,8 +130,10 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,37 +1,22 @@
-// (SemiAnalysisAI/InferenceX main@c08eb51d3bd5 plus open PRs #4094, #4111, #4112, #4141, #4146), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@12dbddac599f plus open PRs #4033, #4162), with SA-specific settings removed.
- "generatedOn": "2026-10-15",
+ "generatedOn": "2026-10-16",
-  "main": "c08eb51d3bd536ae3aac8d9b1843b363411611ff",
+  "main": "12dbddac599f461400aa6a5542d29bc6e40a497c",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +127/-139
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #44665 - [Feat] kernels: Add muse spark operators and collective GEMM (2/5)

- Link: https://github.com/sgl-project/sglang/pull/44665
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` and 6 files; associated commits `456231e2517d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +13752/-17, 13995 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` added +759/-0 (759 lines); hunks: -0,0 +1,759; `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` added +658/-0 (658 lines); hunks: -0,0 +1,658; `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` added +399/-0 (399 lines); hunks: -0,0 +1,399; `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` added +318/-0 (318 lines); hunks: -0,0 +1,318.
- Code diff details:
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` added +759/-0 (759 lines); hunks: -0,0 +1,759
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` added +658/-0 (658 lines); hunks: -0,0 +1,658
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` added +399/-0 (399 lines); hunks: -0,0 +1,399
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` added +318/-0 (318 lines); hunks: -0,0 +1,318
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` added +171/-0 (171 lines); hunks: -0,0 +1,171
- Key code excerpts:

```diff
diff -- python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh
@@ -0,0 +1,759 @@
+/**
+ * \brief Fused post-norm + gated residual + pre-norm for the MuseSpark v1.2 layer boundary.
+ *
+ * branch: [M, H] bf16, the sublayer output.
+ * stream: [M, H] fp32, the residual stream.
+ * output: [M, H] bf16, pre-norm of the new stream (next sublayer input).
diff -- python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh
@@ -0,0 +1,658 @@
+// Fused bf16 all-gather + post-norm + gated residual + pre-norm (MuseSpark v1.2 FFN boundary).
+#include <sgl_kernel/distributed/communicator.cuh>
+#include <tvm/ffi/container/tensor.h>
+#include <tvm/ffi/optional.h>
+#include "norm_residual.cuh"
+#include <algorithm>
diff -- python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh
@@ -0,0 +1,399 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` added +759/-0; `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` added +658/-0; `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` added +399/-0; `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` added +318/-0; `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` added +171/-0; `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh` added +96/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44947 - Revert "[Doc] cookbook: Add Muse Spark Open SWA ratio calculator"

- Link: https://github.com/sgl-project/sglang/pull/44947
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `a8b939da436b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +0/-233, 243 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-29 (29 lines); hunks: -27,35 +27,6 @@ import { config } from "/src/snippets/configs/meta-models/mus....
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-29 (29 lines); hunks: -27,35 +27,6 @@ import { config } from "/src/snippets/configs/meta-models/mus...
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -27,35 +27,6 @@ import { config } from "/src/snippets/configs/meta-models/muse-spark.jsx";
-### SWA ratio calculator
-Enter the total **input + output tokens per request** to estimate `--swa-full-tokens-ratio` for Muse Spark Open's 2,048-token sliding window. Copy the flag into your launch comman
-import { museSparkSwaRatio } from "/src/snippets/_muse_spark_swa_ratio.jsx";
-import { MuseSparkSwaRatioCalculator } from "/src/snippets/_muse_spark_swa_ratio_calculator.jsx";
-<MuseSparkSwaRatioCalculator calculator={museSparkSwaRatio} />
-This is a **steady-state capacity estimate** for equal-length requests. Prefill peaks, page rounding, speculative decoding, and retained prefix caches can require additional capac
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-29
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #44666 - [Feat] srt: Add muse spark runtime, multimodal support and tests (3/5)

- Link: https://github.com/sgl-project/sglang/pull/44666
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/muse_spark_hook.py`, `python/sglang/srt/configs/muse_spark.py`, `python/sglang/srt/layers/muse_spark/__init__.py`, `python/sglang/srt/layers/muse_spark/muse_spark_audio.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` and 15 files; associated commits `d33dd0566a1a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 82 files, +9175/-224, 10625 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` added +1600/-0 (1600 lines); hunks: -0,0 +1,1600; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head, _quantization_name, touching `MuseSpark1xLogitsProcessor, __init__, _compute_lm_head`; `python/sglang/srt/multimodal/processors/muse_spark_omni.py` added +1252/-0 (1252 lines); hunks: -0,0 +1,1252; symbols: PreprocessConfig, token_patch_size, format_timestamp, VideoFeatures, touching `PreprocessConfig, token_patch_size, format_timestamp`; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` added +756/-0 (756 lines); hunks: -0,0 +1,756; symbols: _resolve_moe_runner_backend, _DirectDispatcher, set_quant_config, MuseSpark1xFp4Experts, touching `_resolve_moe_runner_backend, _DirectDispatcher, set_quant_config`; `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` added +644/-0 (644 lines); hunks: -0,0 +1,644; symbols: pad_navit_for_unaligned_cpu_tp, _rope_frequencies, _patch_grid_positions, _apply_rope, touching `pad_navit_for_unaligned_cpu_tp, _rope_frequencies, _patch_grid_positions`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` added +1600/-0 (1600 lines); hunks: -0,0 +1,1600; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head, _quantization_name
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` added +1252/-0 (1252 lines); hunks: -0,0 +1,1252; symbols: PreprocessConfig, token_patch_size, format_timestamp, VideoFeatures
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` added +756/-0 (756 lines); hunks: -0,0 +1,756; symbols: _resolve_moe_runner_backend, _DirectDispatcher, set_quant_config, MuseSpark1xFp4Experts
  - `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` added +644/-0 (644 lines); hunks: -0,0 +1,644; symbols: pad_navit_for_unaligned_cpu_tp, _rope_frequencies, _patch_grid_positions, _apply_rope
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` added +609/-0 (609 lines); hunks: -0,0 +1,609; symbols: _trtllm_bf16_moe_supported, _triton_bf16_moe_supported, MuseSpark1xBf16Experts, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -0,0 +1,1600 @@
+"""Torch-native Muse 1.2 / Muse Spark text model for SGLang.
+BF16 checkpoints run a plain ``torch.nn.functional.linear`` expert loop.
+Serialized ModelOpt NVFP4 expert weights stay packed and are executed by the
+public FlashInfer TRT-LLM MoE kernel via the public ModelOpt quant method. Muse
+applies its post-expert norm between GEMM2 and the top-k combine, which that
+kernel fuses together, so the combine is finished separately by the CuTeDSL op
diff -- python/sglang/srt/multimodal/processors/muse_spark_omni.py
@@ -0,0 +1,1252 @@
+"""Native image, video, and waveform preprocessing for Muse 1.2 Omni."""
+from __future__ import annotations
+import asyncio
+import itertools
+import json
+import logging
diff -- python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
@@ -0,0 +1,756 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` added +1600/-0; `python/sglang/srt/multimodal/processors/muse_spark_omni.py` added +1252/-0; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` added +756/-0; `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` added +644/-0; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` added +609/-0; `python/sglang/srt/models/muse_spark_omni.py` added +476/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #45111 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with twelve open InferenceX PRs

- Link: https://github.com/sgl-project/sglang/pull/45111
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `af9bb2a32d4a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +5095/-1658, 6185 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1076/-179 (1255 lines); hunks: -1,21 +1,71; -36,6 +86,14 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1076/-179 (1255 lines); hunks: -1,21 +1,71; -36,6 +86,14 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,21 +1,71 @@
-// (SemiAnalysisAI/InferenceX main@12dbddac599f plus open PRs #4033, #4162), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@b9c6fc3020f9 plus open PRs #3817, #3933, #4162, #4180, #4209, #4221, #4272, #4279, #4280, #4286, #4300, #4302), with SA-specific settings remove
- "generatedOn": "2026-10-16",
+ "generatedOn": "2026-10-18",
-  "main": "12dbddac599f461400aa6a5542d29bc6e40a497c",
+  "main": "b9c6fc3020f90b2be827b1df5ee35aa7f80bac68",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1076/-179
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #44975 - [CI] tests: Re-enable muse spark B300 PD coverage

- Link: https://github.com/sgl-project/sglang/pull/44975
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`; associated commits `642a671c300b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-6, 14 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-6 (7 lines); hunks: -24,12 +24,7.
- Code diff details:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-6 (7 lines); hunks: -24,12 +24,7
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_muse_spark_12_b300_pd.py
@@ -24,12 +24,7 @@
-register_cuda_ci(
-    est_time=900,
-    stage="base-c",
-    runner_config="8-gpu-b300",
-    disabled="HF cache cleanup race (#44666); until 2026-11-01",
-)
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-6
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45112 - [Refactor] kernels: Regroup operators by computation and dissolve ops/muse_spark

- Link: https://github.com/sgl-project/sglang/pull/45112
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh`, `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py`, `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store_helion.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` and 28 files; associated commits `693d33330647`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 430 files, +9232/-8443, 22890 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: FinalizePushWorkspace, __init__, uses_one_shot_push, can_fuse, touching `FinalizePushWorkspace, __init__, uses_one_shot_push`; `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` renamed +3/-73 (76 lines); hunks: -14,72 +14,16; -101,20 +45,6 @@ def reserve_projection_workspace(comm: Optional[CustomAllRed...; symbols: _jit_module, gemm_ag_supported, reserve_projection_workspace, all_gather, touching `_jit_module, gemm_ag_supported, reserve_projection_workspace`; `python/sglang/srt/models/muse_spark.py` modified +43/-21 (64 lines); hunks: -19,25 +19,23; -48,6 +46,11; symbols: _use_split_bf16_router, _fused_norm_boundary, MuseSpark1xRouter, __init__, touching `_use_split_bf16_router, _fused_norm_boundary, MuseSpark1xRouter`; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-6 (14 lines); hunks: -19,13 +19,15; -35,7 +37,7.
- Code diff details:
  - `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: FinalizePushWorkspace, __init__, uses_one_shot_push, can_fuse
  - `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` renamed +3/-73 (76 lines); hunks: -14,72 +14,16; -101,20 +45,6 @@ def reserve_projection_workspace(comm: Optional[CustomAllRed...; symbols: _jit_module, gemm_ag_supported, reserve_projection_workspace, all_gather
  - `python/sglang/srt/models/muse_spark.py` modified +43/-21 (64 lines); hunks: -19,25 +19,23; -48,6 +46,11; symbols: _use_split_bf16_router, _fused_norm_boundary, MuseSpark1xRouter, __init__
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-6 (14 lines); hunks: -19,13 +19,15; -35,7 +37,7
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +5/-5 (10 lines); hunks: -16,12 +16,12; -31,7 +31,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py
@@ -0,0 +1,139 @@
+"""Borrowed CustomAllReduceV2 push buffers for the fused Muse Spark MoE finalize + all-reduce.
+The kernel is ``FusedPostExpertNormWeightedSumTRTLLM`` in
+``sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce``.
+"""
+import torch
+import torch.distributed as dist
diff -- python/sglang/srt/layers/communication/muse_spark_gemm_ag.py
@@ -14,72 +14,16 @@
-from sglang.kernels.jit.utils import (
-    cache_once,
-    is_arch_support_pdl,
-    load_jit,
-    make_cpp_args,
+from sglang.kernels.ops.communication.muse_spark_all_gather import (
diff -- python/sglang/srt/models/muse_spark.py
@@ -19,25 +19,23 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` added +139/-0; `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` renamed +3/-73; `python/sglang/srt/models/muse_spark.py` modified +43/-21; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-6; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +5/-5; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` renamed +3/-135
  - tests: `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` added +118/-0; `test/registered/kernels/ops/moe/test_muse_spark_routing.py` added +112/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45311 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with five open InferenceX PRs

- Link: https://github.com/sgl-project/sglang/pull/45311
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `9e231077722f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +1803/-2061, 5452 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +76/-298 (374 lines); hunks: -1,72 +1,37; -90,10 +55,6 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +76/-298 (374 lines); hunks: -1,72 +1,37; -90,10 +55,6 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,72 +1,37 @@
-// (SemiAnalysisAI/InferenceX main@b9c6fc3020f9 plus open PRs #3817, #3933, #4162, #4180, #4209, #4221, #4272, #4279, #4280, #4286, #4300, #4302), with SA-specific settings remove
+// (SemiAnalysisAI/InferenceX main@660b5a8dbda9 plus open PRs #3817, #4300, #4327, #4333, #4334), with SA-specific settings removed.
- "generatedOn": "2026-10-18",
+ "generatedOn": "2026-10-19",
-  "main": "b9c6fc3020f90b2be827b1df5ee35aa7f80bac68",
+  "main": "660b5a8dbda948f1042f1f11da354b2d2a39e169",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +76/-298
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45356 - [Fix] muse_spark: support unified KV memory with TRT-LLM

- Link: https://github.com/sgl-project/sglang/pull/45356
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_spark.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`; associated commits `cfec1b91bb33`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +123/-5, 165 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_muse_spark_unified_memory.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: TestMuseSparkUnifiedMemory, setUpClass, tearDownClass, test_gsm8k, touching `TestMuseSparkUnifiedMemory, setUpClass, tearDownClass`; `python/sglang/srt/models/muse_spark.py` modified +5/-1 (6 lines); hunks: -91,7 +91,7; -353,6 +353,10 @@ def __init__(self, config: MuseSparkTextConfig, layer_idx:...; symbols: __init__, _fused_kv_store, touching `__init__, _fused_kv_store`.
- Code diff details:
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: TestMuseSparkUnifiedMemory, setUpClass, tearDownClass, test_gsm8k
  - `python/sglang/srt/models/muse_spark.py` modified +5/-1 (6 lines); hunks: -91,7 +91,7; -353,6 +353,10 @@ def __init__(self, config: MuseSparkTextConfig, layer_idx:...; symbols: __init__, _fused_kv_store
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_muse_spark_unified_memory.py
@@ -0,0 +1,110 @@
+"""Muse Spark unified KV cache coverage with TRT-LLM attention and DFlash2."""
+import json
+import os
+import unittest
+from pathlib import Path
+from types import SimpleNamespace
diff -- python/sglang/srt/models/muse_spark.py
@@ -91,7 +91,7 @@
-from sglang.srt.runtime_context import get_forward, get_parallel
+from sglang.srt.runtime_context import get_forward, get_memory, get_parallel
@@ -353,6 +353,10 @@ def __init__(self, config: MuseSparkTextConfig, layer_idx: int, prefix: str):
+        # Unified pools interleave layers in each token row. Reuse the prefill
+        # path, whose attention-backend cache writer supports these strides.
+        if get_memory().enable_unified_memory:
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_muse_spark_unified_memory.py` added +110/-0
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +5/-1
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_muse_spark_unified_memory.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45428 - [CI] muse_spark: Use complete local checkpoints in model tests

- Link: https://github.com/sgl-project/sglang/pull/45428
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/test/muse_spark_utils.py`, `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`; associated commits `583cfc4d55dd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +66/-10, 137 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +5/-5 (10 lines); hunks: -11,14 +11,14; -53,12 +53,12 @@ class TestMuseSpark12B300PD(SpecDecodingMixin, PDDisaggregat...; symbols: TestMuseSpark12B300PD, setUpClass, touching `TestMuseSpark12B300PD, setUpClass`; `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-5 (10 lines); hunks: -8,12 +8,12; -29,12 +29,12 @@ class TestMuseSparkUnifiedMemory(DefaultServerBase):; symbols: TestMuseSparkUnifiedMemory, setUpClass, touching `TestMuseSparkUnifiedMemory, setUpClass`; `python/sglang/test/muse_spark_utils.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: try_cached_muse_spark_model, touching `try_cached_muse_spark_model`.
- Code diff details:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +5/-5 (10 lines); hunks: -11,14 +11,14; -53,12 +53,12 @@ class TestMuseSpark12B300PD(SpecDecodingMixin, PDDisaggregat...; symbols: TestMuseSpark12B300PD, setUpClass
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-5 (10 lines); hunks: -8,12 +8,12; -29,12 +29,12 @@ class TestMuseSparkUnifiedMemory(DefaultServerBase):; symbols: TestMuseSparkUnifiedMemory, setUpClass
  - `python/sglang/test/muse_spark_utils.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: try_cached_muse_spark_model
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_muse_spark_12_b300_pd.py
@@ -11,14 +11,14 @@
+from sglang.test.muse_spark_utils import try_cached_muse_spark_model
-    try_cached_model,
@@ -53,12 +53,12 @@ class TestMuseSpark12B300PD(SpecDecodingMixin, PDDisaggregationServerBase):
-        # Use the gated-model credential only in this test and its server children.
-        if token := os.environ.get("HF_MUSE_SPARK_TOKEN"):
+        cls.model = try_cached_muse_spark_model(MODEL_PATH)
diff -- test/registered/e2e/models/test_muse_spark_unified_memory.py
@@ -8,12 +8,12 @@
+from sglang.test.muse_spark_utils import try_cached_muse_spark_model
-    try_cached_model,
@@ -29,12 +29,12 @@ class TestMuseSparkUnifiedMemory(DefaultServerBase):
-        # Use the gated-model credential only in this test and its server children.
-        if token := os.environ.get("HF_MUSE_SPARK_TOKEN"):
+        cls.model = try_cached_muse_spark_model(MODEL_PATH)
diff -- python/sglang/test/muse_spark_utils.py
@@ -0,0 +1,56 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +5/-5; `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-5; `python/sglang/test/muse_spark_utils.py` added +56/-0
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`, `python/sglang/test/muse_spark_utils.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45454 - [CI] muse_spark: Move unified memory test to B300

- Link: https://github.com/sgl-project/sglang/pull/45454
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_muse_spark_unified_memory.py`; associated commits `b008ec3de6a6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +3/-3, 27 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7.
- Code diff details:
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_muse_spark_unified_memory.py
@@ -17,7 +17,7 @@
-register_cuda_ci(est_time=800, stage="extra-b", runner_config="4-gpu-b200")
+register_cuda_ci(est_time=800, stage="extra-b", runner_config="8-gpu-b300")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_muse_spark_unified_memory.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- Link: https://github.com/sgl-project/sglang/pull/44993
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`; associated commits `4f8f06faf3ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +2599/-372, 4583 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +2/-1 (3 lines); hunks: -108,11 +108,13 @@ def __init__(; -127,7 +129,6 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-0 (2 lines); hunks: -22,6 +22,7; -110,6 +111,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +2/-1 (3 lines); hunks: -108,11 +108,13 @@ def __init__(; -127,7 +129,6 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-0 (2 lines); hunks: -22,6 +22,7; -110,6 +111,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
@@ -108,11 +108,13 @@ def __init__(
+        self.moe_runner_backend = _resolve_moe_runner_backend()
+            runner_backend=self.moe_runner_backend,
@@ -127,7 +129,6 @@ def __init__(
-        self.moe_runner_backend = _resolve_moe_runner_backend()
diff -- python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py
@@ -22,6 +22,7 @@
+from sglang.srt.layers.moe import MoeRunnerBackend
@@ -110,6 +111,7 @@ def __init__(
+            runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +2/-1; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44994 - [Refactor] moe: Derive routing inputs from the layer and active forward

- Link: https://github.com/sgl-project/sglang/pull/44994
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`; associated commits `299a75ac5d96`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 83 files, +3913/-639, 6572 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-4 (12 lines); hunks: -387,6 +387,9 @@ def _marlin_expert_outputs(; -398,7 +401,7 @@ def _marlin_expert_outputs(; symbols: _marlin_expert_outputs, _forward_marlin, touching `_marlin_expert_outputs, _forward_marlin`.
- Code diff details:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-4 (12 lines); hunks: -387,6 +387,9 @@ def _marlin_expert_outputs(; -398,7 +401,7 @@ def _marlin_expert_outputs(; symbols: _marlin_expert_outputs, _forward_marlin
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
@@ -387,6 +387,9 @@ def _marlin_expert_outputs(
+        from sglang.srt.layers.moe.token_dispatcher.standard import (
+            _map_topk_ids_to_local_experts,
+        )
@@ -398,7 +401,7 @@ def _marlin_expert_outputs(
-            local_topk_ids = expert_map[local_topk_ids]
+            local_topk_ids = _map_topk_ids_to_local_experts(local_topk_ids, expert_map)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #45513 - [Doc] cookbook: Add GLM-5.3 AgentX section and refresh with eight open InferenceX PRs

- Link: https://github.com/sgl-project/sglang/pull/45513
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `1689cb2d5262`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +2698/-1040, 1739 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1887/-709 (2596 lines).
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1887/-709 (2596 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1887/-709
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45629 - [Doc] cookbook: Add Muse Spark Open GB300 Dynamo + SGLang deployments measured with AA AgentPerf

- Link: https://github.com/sgl-project/sglang/pull/45629
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `5f62e23d3051`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +395/-0, 402 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +395/-0 (395 lines); hunks: -48,6 +48,401 @@ import { agentx } from "/src/snippets/agentx/meta-models/mus....
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +395/-0 (395 lines); hunks: -48,6 +48,401 @@ import { agentx } from "/src/snippets/agentx/meta-models/mus...
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -48,6 +48,401 @@ import { agentx } from "/src/snippets/agentx/meta-models/muse-spark-open.jsx";
+### GB300 deployments measured with Artificial Analysis AgentPerf
+Five aggregated Dynamo + SGLang deployments on GB300, measured with the [Artificial Analysis AgentPerf](https://github.com/ArtificialAnalysis/agentperf-client) coding-agent worklo
+- **Container image.** `lmsysorg/sglang:dev-muse-spark-open@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a` with the Dynamo wheels added: `pip install --n
+- **Router.** One Dynamo frontend with the KV-aware router. Session affinity keeps requests that carry the same `X-Dynamo-Session-ID` header on one worker; the AgentPerf client se
+- **Checkpoints.** `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` with the DFlash2 draft `RadixArk/Muse-Spark-Open-DFlash2` (8 draft tokens, FP8 KV cache).
+- **HiCache.** `--hicache-size` is the host tier in GB per rank; scale it to your host memory.
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +395/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45631 - [Perf] logits: Write lm_head logits straight into the fp32 logits buffer

- Link: https://github.com/sgl-project/sglang/pull/45631
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_spark.py`; associated commits `f1e26dc658be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +155/-28, 269 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` modified +12/-2 (14 lines); hunks: -111,9 +111,13 @@ def __init__(self, config, **kwargs):; -126,10 +130,16 @@ def _compute_lm_head(self, hidden_states, lm_head, embeddi...; symbols: __init__, _compute_lm_head, touching `__init__, _compute_lm_head`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` modified +12/-2 (14 lines); hunks: -111,9 +111,13 @@ def __init__(self, config, **kwargs):; -126,10 +130,16 @@ def _compute_lm_head(self, hidden_states, lm_head, embeddi...; symbols: __init__, _compute_lm_head
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -111,9 +111,13 @@ def __init__(self, config, **kwargs):
-    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None):
+    def _compute_lm_head(
+        self, hidden_states, lm_head, embedding_bias=None, *, out=None
+    ):
-            return super()._compute_lm_head(hidden_states, lm_head, embedding_bias)
+            return super()._compute_lm_head(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +12/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #45689 - [Doc] [AMD] cookbook: Add Muse Spark Open MI355X AgentX recipe

- Link: https://github.com/sgl-project/sglang/pull/45689
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `f91b81b82ac7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +44/-0, 51 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +44/-0 (44 lines); hunks: -443,6 +443,50 @@ python3 -m dynamo.sglang \.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +44/-0 (44 lines); hunks: -443,6 +443,50 @@ python3 -m dynamo.sglang \
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -443,6 +443,50 @@ python3 -m dynamo.sglang \
+### MI355X deployment measured with SemiAnalysis InferenceX
+TP8·EP8 with DFlash V2 on 8× MI355X, measured in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) at concurrency 1–64.
+- **Container image.** `lmsysorg/sglang-rocm:muse-spark-open-1020`.
+- **HiCache.** At concurrency 16 and above, add the HiCache flags below. `--hicache-size` is the host tier in GB per rank, so 253 GB needs about 2 TB of host memory across the eig
+'''bash Command
+SGLANG_USE_AITER=1 \
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +44/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45749 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with five open InferenceX PRs

- Link: https://github.com/sgl-project/sglang/pull/45749
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `12370da1157d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +1646/-1122, 5616 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +61/-63 (124 lines); hunks: -1,52 +1,37; -173,18 +158,20 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +61/-63 (124 lines); hunks: -1,52 +1,37; -173,18 +158,20 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,52 +1,37 @@
-// (SemiAnalysisAI/InferenceX main@6046414d2d1a plus open PRs #3930, #4333, #4341, #4342, #4343, #4344, #4346, #4350), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@746150a2786f plus open PRs #3930, #4303, #4333, #4346, #4389), with SA-specific settings removed.
- "generatedOn": "2026-10-20",
+ "generatedOn": "2026-10-21",
-  "main": "6046414d2d1ad2fb17aa857f01fd3146f429b4fc",
+  "main": "746150a2786f5cfe6fc474220d4a3335365f14c4",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +61/-63
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45422 - [Fix] [KDA] cookbook: add MoE runner backend to Muse Spark BF16 recipes

- Link: https://github.com/sgl-project/sglang/pull/45422
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-spark.jsx`; associated commits `e43f6128a0d0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-0, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-0 (3 lines); hunks: -343,6 +343,7 @@ export const config = {; -395,6 +396,7 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-0 (3 lines); hunks: -343,6 +343,7 @@ export const config = {; -395,6 +396,7 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -343,6 +343,7 @@ export const config = {
+        "--moe-runner-backend flashinfer_trtllm",
@@ -395,6 +396,7 @@ export const config = {
+        "--moe-runner-backend flashinfer_trtllm",
@@ -446,6 +448,7 @@ export const config = {
+        "--moe-runner-backend flashinfer_trtllm",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-0
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-spark.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45429 - [Perf] [KDA] cookbook: enable custom all-reduce for GB300 BF16 Muse Spark

- Link: https://github.com/sgl-project/sglang/pull/45429
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-spark.jsx`; associated commits `0ec3fee429b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-1 (4 lines); hunks: -389,7 +389,9 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-1 (4 lines); hunks: -389,7 +389,9 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -389,7 +389,9 @@ export const config = {
-      env: [],
+      // Expandable segments admit the two-node NVL72 TP8 group to custom
+      // all-reduce v2; without them decode all-reduce falls back to NCCL.
+      env: ["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"],
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-spark.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45508 - [Perf] [KDA] muse_spark: Run the one-token router GEMV on CuTe DSL

- Link: https://github.com/sgl-project/sglang/pull/45508
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py`, `python/sglang/srt/models/muse_spark.py`, `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`; associated commits `851419717a14`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +351/-0, 378 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` modified +7/-0 (7 lines); hunks: -30,6 +30,10; -231,6 +235,9 @@ def forward_split2(self, hidden_states: torch.Tensor) -> tor...; symbols: forward_split2, forward, touching `forward_split2, forward`; `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` added +203/-0 (203 lines); hunks: -0,0 +1,203; symbols: _experts_per_cta, _is_sm100_family, router_gemv_cute_eligible, router_gemv_cute, touching `_experts_per_cta, _is_sm100_family, router_gemv_cute_eligible`; `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: _router, _inputs, _check, test_router_logits_semantics, touching `_router, _inputs, _check`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` modified +7/-0 (7 lines); hunks: -30,6 +30,10; -231,6 +235,9 @@ def forward_split2(self, hidden_states: torch.Tensor) -> tor...; symbols: forward_split2, forward
  - `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` added +203/-0 (203 lines); hunks: -0,0 +1,203; symbols: _experts_per_cta, _is_sm100_family, router_gemv_cute_eligible, router_gemv_cute
  - `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: _router, _inputs, _check, test_router_logits_semantics
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -30,6 +30,10 @@
+from sglang.kernels.ops.gemm.muse_spark_router_gemv_cutedsl import (
+    router_gemv_cute,
+    router_gemv_cute_eligible,
+)
@@ -231,6 +235,9 @@ def forward_split2(self, hidden_states: torch.Tensor) -> torch.Tensor:
+        # Decode-sized FP32 logits: one CuTe GEMV instead of cuBLAS split-K + reduce.
diff -- python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py
@@ -0,0 +1,203 @@
+"""CuTe DSL skinny FP32 router GEMV for MuseSpark decode: ``logits[T, E] = x[T, K] @ w[E, K]^T``.
+cuBLAS runs this as a split-K GEMV plus a separate reduction kernel on the router side
+stream, which then finishes after the main-stream expert input and stalls the MoE.
+Here one CTA owns one (T = 1) or two weight rows over the whole K range: each thread
+issues all of its 16-byte weight loads before the first FMA, streams the T token rows
+of x against them, and the partial sums are reduced by a butterfly shuffle within each
diff -- test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py
@@ -0,0 +1,132 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +7/-0; `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` added +203/-0
  - tests: `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` added +132/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45637 - [Perf] [KDA] muse_spark: use BLOCK_M 240 for BF16 MegaMoE prefill shards

- Link: https://github.com/sgl-project/sglang/pull/45637
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py`; associated commits `635836129b80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +56/-1, 84 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py` modified +56/-1 (57 lines); hunks: -8,14 +8,24; -306,6 +316,49 @@ def _get_symm_buffer(layer, group, capacity, device):; symbols: _dimensions, _get_symm_buffer, _heuristic_block_m, _tile_override, touching `_dimensions, _get_symm_buffer, _heuristic_block_m`.
- Code diff details:
  - `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py` modified +56/-1 (57 lines); hunks: -8,14 +8,24; -306,6 +316,49 @@ def _get_symm_buffer(layer, group, capacity, device):; symbols: _dimensions, _get_symm_buffer, _heuristic_block_m, _tile_override
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py
@@ -8,14 +8,24 @@
+import contextlib
+import functools
+import os
+# DeepGEMM reads this on every MegaMoE launch; an empty value keeps its heuristic.
+_TILES_ENV = "DG_MEGA_MOE_TILES"
+# (CTA pair, BLOCK_M, STORE_BLOCK_M, BLOCK_K bytes, epilogue warpgroups). With
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py` modified +56/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #45845 - [Fix] CI: add missing entry point to Muse Spark router test

- Link: https://github.com/sgl-project/sglang/pull/45845
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`; associated commits `913e91ed51fd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-0, 17 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +6/-0 (6 lines); hunks: -9,6 +9,8; -130,3 +132,7 @@ def test_router_tf32_precision_keeps_multi_row_on_cublas():; symbols: test_router_tf32_precision_keeps_multi_row_on_cublas, touching `test_router_tf32_precision_keeps_multi_row_on_cublas`.
- Code diff details:
  - `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +6/-0 (6 lines); hunks: -9,6 +9,8; -130,3 +132,7 @@ def test_router_tf32_precision_keeps_multi_row_on_cublas():; symbols: test_router_tf32_precision_keeps_multi_row_on_cublas
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py
@@ -9,6 +9,8 @@
+import sys
@@ -130,3 +132,7 @@ def test_router_tf32_precision_keeps_multi_row_on_cublas():
+if __name__ == "__main__":
+    sys.exit(pytest.main([__file__, "-v"]))
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +6/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45700 - [Feat] HiCache: Support fused DFLASH KV in unified hybrid SWA pools

- Link: https://github.com/sgl-project/sglang/pull/45700
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_muse_spark_unified_memory.py`; associated commits `698651acd065`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +163/-28, 324 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-2 (7 lines); hunks: -1,4 +1,4; -63,6 +63,9 @@ def setUpClass(cls):; symbols: setUpClass, tearDownClass, test_gsm8k, touching `setUpClass, tearDownClass, test_gsm8k`; `python/sglang/srt/mem_cache/kv_cache_configurator.py` modified +47/-26 (73 lines); hunks: -819,9 +819,9 @@ def _fused_draft_from_target_buffer(self, alloc):; -832,9 +832,8 @@ def _fused_draft_from_target_buffer(self, alloc):; symbols: _fused_draft_from_target_buffer, _fused_draft_decision, touching `_fused_draft_from_target_buffer, _fused_draft_decision`; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +56/-0 (56 lines); hunks: -44,6 +44,7; -1755,6 +1756,61 @@ def build_swa_draft_pools(; symbols: build_swa_draft_pools, validate_fused_hicache_draft, build_hicache_draft_sidecars, touching `build_swa_draft_pools, validate_fused_hicache_draft, build_hicache_draft_sidecars`; `python/sglang/srt/speculative/base_spec_worker.py` modified +29/-0 (29 lines); hunks: -24,6 +24,7; -279,6 +280,24 @@ def _build_hicache_draft_plan(self) -> HiCacheDraftPlan:; symbols: HiCacheDraftMode, _build_hicache_draft_plan, init_hicache_draft_plan, _wait_for_fused_hicache_load, touching `HiCacheDraftMode, _build_hicache_draft_plan, init_hicache_draft_plan`.
- Code diff details:
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-2 (7 lines); hunks: -1,4 +1,4; -63,6 +63,9 @@ def setUpClass(cls):; symbols: setUpClass, tearDownClass, test_gsm8k
  - `python/sglang/srt/mem_cache/kv_cache_configurator.py` modified +47/-26 (73 lines); hunks: -819,9 +819,9 @@ def _fused_draft_from_target_buffer(self, alloc):; -832,9 +832,8 @@ def _fused_draft_from_target_buffer(self, alloc):; symbols: _fused_draft_from_target_buffer, _fused_draft_decision
  - `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +56/-0 (56 lines); hunks: -44,6 +44,7; -1755,6 +1756,61 @@ def build_swa_draft_pools(; symbols: build_swa_draft_pools, validate_fused_hicache_draft, build_hicache_draft_sidecars
  - `python/sglang/srt/speculative/base_spec_worker.py` modified +29/-0 (29 lines); hunks: -24,6 +24,7; -279,6 +280,24 @@ def _build_hicache_draft_plan(self) -> HiCacheDraftPlan:; symbols: HiCacheDraftMode, _build_hicache_draft_plan, init_hicache_draft_plan, _wait_for_fused_hicache_load
  - `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +14/-0 (14 lines); hunks: -125,6 +125,20 @@ def maybe_register_hicache_draft(; symbols: maybe_register_hicache_draft
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_muse_spark_unified_memory.py
@@ -1,4 +1,4 @@
-"""Muse Spark unified KV cache coverage with TRT-LLM attention and DFlash2."""
+"""Muse Spark unified KV + HiCache coverage with TRT-LLM and fused DFlash2."""
@@ -63,6 +63,9 @@ def setUpClass(cls):
+            "--enable-hierarchical-cache",
+            "--hicache-size",
+            "200",
diff -- python/sglang/srt/mem_cache/kv_cache_configurator.py
@@ -819,9 +819,9 @@ def _fused_draft_from_target_buffer(self, alloc):
-        # The region holds rows in the target's KV dtype; a draft that resolved
-        # its own would read and write them as something else. Compare the KV
-        # dtypes, not their storage: every fp8 flavor is stored as uint8.
+        # The draft's resolved dtype must match its region, which can differ
+        # from the target's rows. Compare logical KV dtypes, not their storage:
+        # every fp8 flavor is stored as uint8.
diff -- python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py
@@ -44,6 +44,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-2
  - runtime: `python/sglang/srt/mem_cache/kv_cache_configurator.py` modified +47/-26; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +56/-0; `python/sglang/srt/speculative/base_spec_worker.py` modified +29/-0; `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +14/-0; `python/sglang/srt/mem_cache/kv_cache_dtype.py` modified +11/-0; `python/sglang/srt/speculative/dflash_worker_v2.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_muse_spark_unified_memory.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #44554 - [Perf] [NVIDIA] muse-spark-open: Fuse pre-expert RMSNorm with static-scale NVFP4 quantization

- Link: https://github.com/sgl-project/sglang/pull/44554
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh`, `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`; associated commits `f2873f16136a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +109/-32, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +9/-2 (11 lines); hunks: -24,6 +24,7; -584,9 +585,15 @@ def prepare_input(; symbols: prepare_input, touching `prepare_input`; `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` modified +59/-24 (83 lines); hunks: -6,11 +6,14; -38,6 +41,7 @@ struct NormFp4QuantParams {; `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py` modified +41/-6 (47 lines); hunks: -1,7 +1,7; -48,9 +48,16 @@ def _jit_module(hidden_size: int, num_threads: int) -> Module:; symbols: _jit_module, _fused_norm_fp4_quant_jit, fused_norm_fp4_quant, fused_norm_fp4_quant_static, touching `_jit_module, _fused_norm_fp4_quant_jit, fused_norm_fp4_quant`.
- Code diff details:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +9/-2 (11 lines); hunks: -24,6 +24,7; -584,9 +585,15 @@ def prepare_input(; symbols: prepare_input
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` modified +59/-24 (83 lines); hunks: -6,11 +6,14; -38,6 +41,7 @@ struct NormFp4QuantParams {
  - `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py` modified +41/-6 (47 lines); hunks: -1,7 +1,7; -48,9 +48,16 @@ def _jit_module(hidden_size: int, num_threads: int) -> Module:; symbols: _jit_module, _fused_norm_fp4_quant_jit, fused_norm_fp4_quant, fused_norm_fp4_quant_static
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
@@ -24,6 +24,7 @@
+    fused_norm_fp4_quant_static,
@@ -584,9 +585,15 @@ def prepare_input(
+        elif pre_expert_norm is not None:
+            per_token_scale = None
+            hs_fp4, hs_scale_linear = fused_norm_fp4_quant_static(
+                hidden_states,
diff -- python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh
@@ -6,11 +6,14 @@
- * per_token_scale: [M] fp32.
+ * per_token_scale: [M] fp32; per-token mode only.
+ * global_scale: [1] fp32 static encode scale (w13_input_scale_quant); static mode only.
+ * Static mode reproduces FlashInfer's CUDA `fp4_quantize(global_sf, sf_vec_size=16,
+ * is_sf_swizzled_layout=False)` the same way.
@@ -38,6 +41,7 @@ struct NormFp4QuantParams {
diff -- python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py
@@ -1,7 +1,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +9/-2; `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` modified +59/-24; `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py` modified +41/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh`, `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46005 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with seven open InferenceX PRs

- Link: https://github.com/sgl-project/sglang/pull/46005
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `02d244513871`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +2331/-2004, 7001 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +473/-425 (898 lines); hunks: -1,37 +1,47; -71,8 +81,8 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +473/-425 (898 lines); hunks: -1,37 +1,47; -71,8 +81,8 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,37 +1,47 @@
-// (SemiAnalysisAI/InferenceX main@746150a2786f plus open PRs #3930, #4303, #4333, #4346, #4389), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@39b1aab8c009 plus open PRs #4333, #4346, #4398, #4400, #4401, #4404, #4417), with SA-specific settings removed.
- "generatedOn": "2026-10-21",
+ "generatedOn": "2026-10-22",
-  "main": "746150a2786f5cfe6fc474220d4a3335365f14c4",
+  "main": "39b1aab8c009ac29bafd2dbe75a99c2273dc3ac3",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +473/-425
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45462 - [Perf] moe: Preserve Marlin workspace and route-count budgets

- Link: https://github.com/sgl-project/sglang/pull/45462
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`; associated commits `8b9b992e417a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +1172/-225, 2241 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +29/-7 (36 lines); hunks: -382,7 +382,8 @@ def _marlin_expert_outputs(; -416,7 +417,9 @@ def _marlin_expert_outputs(; symbols: _marlin_expert_outputs, touching `_marlin_expert_outputs`; `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +76/-6 (82 lines); hunks: -76,6 +76,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_firs...; -85,7 +86,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_firs...; symbols: _post_expert_reference, test_post_expert_finalize_triton, test_post_expert_finalize_preserves_input_layout, touching `_post_expert_reference, test_post_expert_finalize_triton, test_post_expert_finalize_preserves_input_layout`; `python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py` modified +15/-10 (25 lines); hunks: -21,6 +21,7 @@ def _post_expert_norm_weighted_sum_kernel(; -55,7 +56,10 @@ def _post_expert_norm_weighted_sum_kernel(; symbols: _post_expert_norm_weighted_sum_kernel, fused_post_expert_norm_weighted_sum, touching `_post_expert_norm_weighted_sum_kernel, fused_post_expert_norm_weighted_sum`.
- Code diff details:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +29/-7 (36 lines); hunks: -382,7 +382,8 @@ def _marlin_expert_outputs(; -416,7 +417,9 @@ def _marlin_expert_outputs(; symbols: _marlin_expert_outputs
  - `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +76/-6 (82 lines); hunks: -76,6 +76,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_firs...; -85,7 +86,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_firs...; symbols: _post_expert_reference, test_post_expert_finalize_triton, test_post_expert_finalize_preserves_input_layout
  - `python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py` modified +15/-10 (25 lines); hunks: -21,6 +21,7 @@ def _post_expert_norm_weighted_sum_kernel(; -55,7 +56,10 @@ def _post_expert_norm_weighted_sum_kernel(; symbols: _post_expert_norm_weighted_sum_kernel, fused_post_expert_norm_weighted_sum
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
@@ -382,7 +382,8 @@ def _marlin_expert_outputs(
-    ) -> torch.Tensor:
+    ) -> tuple[torch.Tensor, torch.Tensor]:
+        """Project local routes; finalization skips undefined inactive slots."""
@@ -416,7 +417,9 @@ def _marlin_expert_outputs(
-                moe_align_single_token(local_topk_ids, block_size_m)
+                moe_align_single_token(
diff -- test/registered/kernels/ops/moe/test_muse_spark_routing.py
@@ -76,6 +76,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_first, ids):
+        scores = torch.where(ids >= 0, scores, torch.zeros_like(scores))
@@ -85,7 +86,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_first, ids):
-@pytest.mark.parametrize("num_tokens", [5, 64])
+@pytest.mark.parametrize("num_tokens", [1, 31, 32])
@@ -94,16 +95,85 @@ def test_post_expert_finalize_triton(num_tokens, weight_first, with_ids):
-    ids = (
diff -- python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py
@@ -21,6 +21,7 @@ def _post_expert_norm_weighted_sum_kernel(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +29/-7; `python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py` modified +15/-10
  - tests: `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +76/-6
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/moe/test_muse_spark_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #46388 - [Refactor] linker: Use dedicated configuration throughout linker setup

- Link: https://github.com/sgl-project/sglang/pull/46388
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `3dfb166322ca`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +107/-59, 427 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1/-1 (2 lines); hunks: -120,7 +120,7 @@ export const agentx = {; `python/sglang/srt/mem_cache/unified_cache/linker_factory.py` modified +44/-7 (51 lines); hunks: -4,8 +4,9; -21,19 +22,55; symbols: get_startup_linker_config, create_unified_cache_linker, touching `get_startup_linker_config, create_unified_cache_linker`; `python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py` modified +1/-19 (20 lines); hunks: -26,7 +26,6; -131,19 +130,6 @@ def _materialize_cpu_indices(indices: torch.Tensor) -> torc...; symbols: _materialize_cpu_indices, _parse_storage_extra_config, UMBPDirectLinker, __init__, touching `_materialize_cpu_indices, _parse_storage_extra_config, UMBPDirectLinker`; `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py` modified +1/-9 (10 lines); hunks: -14,9 +14,6; -28,7 +25,6; symbols: __init__, touching `__init__`.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1/-1 (2 lines); hunks: -120,7 +120,7 @@ export const agentx = {
  - `python/sglang/srt/mem_cache/unified_cache/linker_factory.py` modified +44/-7 (51 lines); hunks: -4,8 +4,9; -21,19 +22,55; symbols: get_startup_linker_config, create_unified_cache_linker
  - `python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py` modified +1/-19 (20 lines); hunks: -26,7 +26,6; -131,19 +130,6 @@ def _materialize_cpu_indices(indices: torch.Tensor) -> torc...; symbols: _materialize_cpu_indices, _parse_storage_extra_config, UMBPDirectLinker, __init__
  - `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py` modified +1/-9 (10 lines); hunks: -14,9 +14,6; -28,7 +25,6; symbols: __init__
  - `python/sglang/srt/arg_groups/fields/memory.py` modified +3/-1 (4 lines); hunks: -226,7 +226,9 @@ class Memory(msgspec.Struct):; symbols: Memory, name
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -120,7 +120,7 @@ export const agentx = {
-   ["--hicache-storage-backend-extra-config", "{\"enable_group_semantics\":true}"],
+   ["--unified-cache-external-linker-config", "{\"enable_group_semantics\":true}"],
diff -- python/sglang/srt/mem_cache/unified_cache/linker_factory.py
@@ -4,8 +4,9 @@
+import logging
-from typing import TYPE_CHECKING
+from typing import TYPE_CHECKING, Any
@@ -21,19 +22,55 @@
+logger = logging.getLogger(__name__)
+def get_startup_linker_config() -> dict[str, Any] | None:
diff -- python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py
@@ -26,7 +26,6 @@
-    get_memory,
@@ -131,19 +130,6 @@ def _materialize_cpu_indices(indices: torch.Tensor) -> torch.Tensor:
-def _parse_storage_extra_config(raw_config):
-    # Keep the linker module importable in CPU-only unit tests. The hybrid
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1/-1
  - runtime: `python/sglang/srt/mem_cache/unified_cache/linker_factory.py` modified +44/-7; `python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py` modified +1/-19; `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py` modified +1/-9; `python/sglang/srt/arg_groups/fields/memory.py` modified +3/-1; `python/sglang/srt/mem_cache/registry.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/mem_cache/unified_cache/linker_factory.py`, `python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py`, `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46506 - [Doc] cookbook: Add MiniMax-M3.1-Flash AgentX launches and refresh with nine InferenceX PRs

- Link: https://github.com/sgl-project/sglang/pull/46506
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `3f29ad11451c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +4026/-887, 6689 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +154/-91 (245 lines); hunks: -1,47 +1,57; -120,7 +130,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +154/-91 (245 lines); hunks: -1,47 +1,57; -120,7 +130,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,47 +1,57 @@
-// (SemiAnalysisAI/InferenceX main@39b1aab8c009 plus open PRs #4333, #4346, #4398, #4400, #4401, #4404, #4417), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@1c3e892a8493 plus open PRs #4333, #4346, #4417, #4434, #4455, #4490, #4491, #4492, #4524), with SA-specific settings removed.
- "generatedOn": "2026-10-22",
+ "generatedOn": "2026-10-25",
-  "main": "39b1aab8c009ac29bafd2dbe75a99c2273dc3ac3",
+  "main": "1c3e892a8493ae4bc6b25bc688ccd6d6916742c3",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +154/-91
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #46547 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with MiniMax-M3.1-Flash B200 / GB200 HiCache points

- Link: https://github.com/sgl-project/sglang/pull/46547
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `d42e1ee7e10a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +273/-147, 743 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +10/-15 (25 lines); hunks: -1,31 +1,26; -34,9 +29,9 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +10/-15 (25 lines); hunks: -1,31 +1,26; -34,9 +29,9 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,31 +1,26 @@
-// (SemiAnalysisAI/InferenceX main@1c3e892a8493 plus open PRs #4333, #4346, #4417, #4434, #4455, #4490, #4491, #4492, #4524), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@65a6dd197872 plus open PRs #4333, #4346, #4417, #4434, #4455, #4490, #4491, #4524), with SA-specific settings removed.
- "generatedOn": "2026-10-25",
+ "generatedOn": "2026-10-26",
-  "main": "1c3e892a8493ae4bc6b25bc688ccd6d6916742c3",
+  "main": "65a6dd1978720f65099fea8c4d5ac5eddfdfd8d7",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +10/-15
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #46807 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with DeepSeek-V4 B200 DSpark6 disagg and Muse Spark GB300 points

- Link: https://github.com/sgl-project/sglang/pull/46807
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `359bfc1950b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +2318/-723, 4237 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +563/-43 (606 lines); hunks: -1,52 +1,77; -738,7 +763,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +563/-43 (606 lines); hunks: -1,52 +1,77; -738,7 +763,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,52 +1,77 @@
-// (SemiAnalysisAI/InferenceX main@65a6dd197872 plus open PRs #4333, #4346, #4417, #4434, #4455, #4490, #4491, #4524), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@7ca692b9afea plus open PRs #4203, #4324, #4333, #4417, #4449, #4454, #4455, #4509, #4515, #4524, #4529, #4536, #4556), with SA-specific settings
- "generatedOn": "2026-10-26",
+ "generatedOn": "2026-10-27",
-  "main": "65a6dd1978720f65099fea8c4d5ac5eddfdfd8d7",
+  "main": "7ca692b9afea00363297b5eab4ef9b5e72c982fe",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +563/-43
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #46948 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 67de4b34

- Link: https://github.com/sgl-project/sglang/pull/46948
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `61cf95442a19`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +558/-996, 2268 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +36/-39 (75 lines); hunks: -1,36 +1,21; -39,38 +24,48 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +36/-39 (75 lines); hunks: -1,36 +1,21; -39,38 +24,48 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,36 +1,21 @@
-// (SemiAnalysisAI/InferenceX main@7ca692b9afea plus open PRs #4203, #4324, #4333, #4417, #4449, #4454, #4455, #4509, #4515, #4524, #4529, #4536, #4556), with SA-specific settings
+// (SemiAnalysisAI/InferenceX main@67de4b34ee14 plus open PRs #4203, #4324, #4333, #4417, #4449, #4454, #4455, #4509, #4515, #4524, #4529, #4536), with SA-specific settings remove
-  "main": "7ca692b9afea00363297b5eab4ef9b5e72c982fe",
+  "main": "67de4b34ee1419b2a31c0e7200964a6e78015be4",
-   "4556": {
-    "run": null,
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +36/-39
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #47027 - [Doc] cookbook: Drop purged SemiAnalysis AgentX runs and refresh to InferenceX main 253c38bf

- Link: https://github.com/sgl-project/sglang/pull/47027
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `830103398ac9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1831/-1272, 4442 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +31/-41 (72 lines); hunks: -1,16 +1,36; -37,36 +57,6 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +31/-41 (72 lines); hunks: -1,16 +1,36; -37,36 +57,6 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,16 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@67de4b34ee14 plus open PRs #4203, #4324, #4333, #4417, #4449, #4454, #4455, #4509, #4515, #4524, #4529, #4536), with SA-specific settings remove
+// (SemiAnalysisAI/InferenceX main@253c38bf7ce6 plus open PRs #4333, #4454, #4455, #4509, #4524, #4556, #4595, #4598, #4599, #4600), with SA-specific settings removed.
- "generatedOn": "2026-10-27",
+ "generatedOn": "2026-10-28",
-  "main": "67de4b34ee1419b2a31c0e7200964a6e78015be4",
+  "main": "253c38bf7ce671e445676dbc5cf674335f6c569a",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +31/-41
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #46990 - [Refactor] attention: Use typed KV views and shared layer routing

- Link: https://github.com/sgl-project/sglang/pull/46990
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_spark.py`; associated commits `d5bc823ad58a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 196 files, +3816/-2904, 14352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` modified +2/-2 (4 lines); hunks: -393,8 +393,8 @@ def _fused_kv_store(; symbols: _fused_kv_store, touching `_fused_kv_store`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` modified +2/-2 (4 lines); hunks: -393,8 +393,8 @@ def _fused_kv_store(; symbols: _fused_kv_store
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -393,8 +393,8 @@ def _fused_kv_store(
-        k_cache = pool.get_key_buffer(self.layer_idx)
-        v_cache = pool.get_value_buffer(self.layer_idx)
+        k_cache = pool.layer_router.read(self.layer_idx).key()
+        v_cache = pool.layer_router.read(self.layer_idx).value()
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47214 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 70a76017

- Link: https://github.com/sgl-project/sglang/pull/47214
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `b069d22a9c37`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +800/-1995, 4335 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +14/-412 (426 lines); hunks: -1,58 +1,38; -748,7 +728,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +14/-412 (426 lines); hunks: -1,58 +1,38; -748,7 +728,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,58 +1,38 @@
-// (SemiAnalysisAI/InferenceX main@253c38bf7ce6 plus open PRs #4333, #4454, #4455, #4509, #4524, #4556, #4595, #4598, #4599, #4600), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@70a7601777e6 plus open PRs #4333, #4524, #4556, #4595, #4603, #4627), with SA-specific settings removed.
-  "main": "253c38bf7ce671e445676dbc5cf674335f6c569a",
+  "main": "70a7601777e6795c52a52b4dcde0022e0b93f773",
-   "4600": {
+   "4627": {
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +14/-412
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #47300 - [Fix] TensorMatcher: keep symbol device/dtype options; use kDLGPU aliases

- Link: https://github.com/sgl-project/sglang/pull/47300
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh`; associated commits `f00cd37b4696`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 112 files, +272/-244, 1826 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +1/-1 (2 lines); hunks: -134,7 +134,7 @@ struct MuseSparkAllGather {; `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +1/-1 (2 lines); hunks: -536,7 +536,7 @@ struct MuseSparkAllGatherNormResidual {; `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +1/-1 (2 lines); hunks: -311,7 +311,7 @@ struct NormGateKernel {; `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh` modified +1/-1 (2 lines); hunks: -67,7 +67,7 @@ void muse_spark_row_sum(.
- Code diff details:
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +1/-1 (2 lines); hunks: -134,7 +134,7 @@ struct MuseSparkAllGather {
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +1/-1 (2 lines); hunks: -536,7 +536,7 @@ struct MuseSparkAllGatherNormResidual {
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +1/-1 (2 lines); hunks: -311,7 +311,7 @@ struct NormGateKernel {
  - `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh` modified +1/-1 (2 lines); hunks: -67,7 +67,7 @@ void muse_spark_row_sum(
- Key code excerpts:

```diff
diff -- python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh
@@ -134,7 +134,7 @@ struct MuseSparkAllGather {
-    device.set_options<kDLCUDA>();
+    device.set_options<kDLGPU>();
diff -- python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh
@@ -536,7 +536,7 @@ struct MuseSparkAllGatherNormResidual {
-    device_.set_options<kDLCUDA>();
+    device_.set_options<kDLGPU>();
diff -- python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh
@@ -311,7 +311,7 @@ struct NormGateKernel {
-    device.set_options<kDLCUDA>();
+    device.set_options<kDLGPU>();
diff -- python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh
@@ -67,7 +67,7 @@ void muse_spark_row_sum(
-  device_.set_options<kDLCUDA>();
+  device_.set_options<kDLGPU>();
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +1/-1; `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +1/-1; `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +1/-1; `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47394 - [Doc] [AMD] cookbook: Update Muse Spark Open MI355X AgentX recipe to the 1027 image

- Link: https://github.com/sgl-project/sglang/pull/47394
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `975232c64dff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +18/-5, 39 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +18/-5 (23 lines); hunks: -445,10 +445,11 @@ python3 -m dynamo.sglang \; -479,9 +480,21 @@ python -m sglang.launch_server \.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +18/-5 (23 lines); hunks: -445,10 +445,11 @@ python3 -m dynamo.sglang \; -479,9 +480,21 @@ python -m sglang.launch_server \
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -445,10 +445,11 @@ python3 -m dynamo.sglang \
-TP8·EP8 with DFlash V2 on 8× MI355X, measured in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) at concurrency 1–64.
+DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) at concurrency 1–40: TP8·EP8 with the AMD monokernels at low concurrency, TP4·EP4
-- **Container image.** `lmsysorg/sglang-rocm:muse-spark-open-1020`.
-- **HiCache.** At concurrency 16 and above, add the HiCache flags below. `--hicache-size` is the host tier in GB per rank, so 253 GB needs about 2 TB of host memory across the eig
+- **Container image.** `lmsysorg/sglang-rocm:muse-spark-open-1027`.
+- **Monokernels.** At low concurrency, add the monokernel flags below.
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +18/-5
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #47422 - [Doc] [AMD] cookbook: Update muse-spark recipe 1030

- Link: https://github.com/sgl-project/sglang/pull/47422
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `464187fa9529`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +34/-2, 59 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +34/-2 (36 lines); hunks: -449,7 +449,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](h...; -487,9 +487,39 @@ python -m sglang.launch_server \.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +34/-2 (36 lines); hunks: -449,7 +449,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](h...; -487,9 +487,39 @@ python -m sglang.launch_server \
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -449,7 +449,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](https://inferencex.se
-- **HiCache.** At high concurrency, add the TP4 HiCache flags below instead. `--hicache-size` is the host tier in GB per rank, so 310 GB needs about 1.24 TB of host memory across
+- **HiCache.** At high concurrency, add one of the TP4 HiCache blocks below instead. Use the 10–24 block through concurrency 24 and the 28–40 block above it. Within each block, se
@@ -487,9 +487,39 @@ python -m sglang.launch_server \
-'''bash HiCache (high concurrency)
+At concurrency 1, set `--max-running-requests 1`, `--cuda-graph-max-bs-decode 1`, and leave `--prefill-decode-interval` at the base value of 20.
+'''bash HiCache (concurrency 10-24)
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +34/-2
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #47464 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main ea8b3439

- Link: https://github.com/sgl-project/sglang/pull/47464
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `9691e711cd03`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +797/-497, 2059 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +504/-181 (685 lines); hunks: -1,16 +1,16; -20,18 +20,13 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +504/-181 (685 lines); hunks: -1,16 +1,16; -20,18 +20,13 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,16 +1,16 @@
-// (SemiAnalysisAI/InferenceX main@70a7601777e6 plus open PRs #4333, #4524, #4556, #4595, #4603, #4627), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ea8b34394a60 plus open PRs #4333, #4454, #4595, #4603, #4670), with SA-specific settings removed.
- "generatedOn": "2026-10-28",
+ "generatedOn": "2026-10-30",
-  "main": "70a7601777e6795c52a52b4dcde0022e0b93f773",
+  "main": "ea8b34394a603396d681e3c3d466d81cc885779b",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +504/-181
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #47539 - [Doc] cookbook: Use latest image for Muse Spark Open deployment

- Link: https://github.com/sgl-project/sglang/pull/47539
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`; associated commits `93aefdf0c540`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +5/-5, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4 (8 lines); hunks: -51,10 +51,10 @@ export const config = {; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ tag: NEW.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4 (8 lines); hunks: -51,10 +51,10 @@ export const config = {
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ tag: NEW
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -51,10 +51,10 @@ export const config = {
-    b300: "lmsysorg/sglang:dev-muse-spark-open",
-    gb300: "lmsysorg/sglang:dev-muse-spark-open",
-    b200: "lmsysorg/sglang:dev-muse-spark-open",
-    h200: "lmsysorg/sglang:dev-muse-spark-open",
+    b300: "lmsysorg/sglang:latest",
+    gb300: "lmsysorg/sglang:latest",
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -11,7 +11,7 @@ tag: NEW
-docker pull lmsysorg/sglang:dev-muse-spark-open     # NVIDIA B300 / GB300 / B200 / H200
+docker pull lmsysorg/sglang:latest                # NVIDIA B300 / GB300 / B200 / H200
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45360 - [Doc] cookbook: add Muse Spark unified memory control

- Link: https://github.com/sgl-project/sglang/pull/45360
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`; associated commits `05fb1c98ad06`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +21/-3, 56 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +18/-2 (20 lines); hunks: -1,4 +1,4; -193,6 +193,18 @@ export const config = {; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-1 (4 lines); hunks: -20,7 +20,7 @@ The deployment panel can render a complete `docker run` comman...; -31,6 +31,8 @@ import { config } from "/src/snippets/configs/meta-models/muse....
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +18/-2 (20 lines); hunks: -1,4 +1,4; -193,6 +193,18 @@ export const config = {
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-1 (4 lines); hunks: -20,7 +20,7 @@ The deployment panel can render a complete `docker run` comman...; -31,6 +31,8 @@ import { config } from "/src/snippets/configs/meta-models/muse...
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -1,4 +1,4 @@
-// Muse Spark Open Deployment recipes preserve the original default commands.
+// Muse Spark Open Deployment recipes select unified KV memory by strategy.
@@ -193,6 +193,18 @@ export const config = {
+      {
+        id: "unifiedMemory", title: "Unified Memory",
+        stripPrefixes: ["--enable-unified-memory"],
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -20,7 +20,7 @@ The deployment panel can render a complete `docker run` command for the selected
-Choose your **Hardware Platform**, **Strategy**, and **Quantization** below. The default is **B300 / Low Latency / NVFP4**. **Low Latency** keeps the existing deployment settings;
+Choose your **Hardware Platform**, **Strategy**, and **Quantization** below. The default is **B300 / Low Latency / NVFP4**. **Low Latency** keeps unified memory disabled; **High T
@@ -31,6 +31,8 @@ import { config } from "/src/snippets/configs/meta-models/muse-spark.jsx";
+The **Unified Memory** control has **Enable** and **Disable** options. It initially inherits the current Deployment command and resets to that command when you change the Deployme
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +18/-2; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45683 - [Feat] muse-spark: Infer hardware launch defaults and simplify cookbook recipes

- Link: https://github.com/sgl-project/sglang/pull/45683
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `python/sglang/srt/arg_groups/muse_spark_hook.py`; associated commits `98979301a188`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +355/-59, 595 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +7/-41 (48 lines); hunks: -1,4 +1,5; -137,6 +138,7 @@ export const config = {; `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +64/-2 (66 lines); hunks: -1,12 +1,18; -32,7 +38,7 @@ def _muse_spark_arch_of(hf_config: Any) -> str | None:; symbols: _muse_spark_arch_of, apply_muse_spark_env_defaults, _apply_muse_spark_launch_defaults, touching `_muse_spark_arch_of, apply_muse_spark_env_defaults, _apply_muse_spark_launch_defaults`; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +2/-0 (2 lines); hunks: -22,6 +22,8 @@ The deployment panel can render a complete `docker run` comman....
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +7/-41 (48 lines); hunks: -1,4 +1,5; -137,6 +138,7 @@ export const config = {
  - `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +64/-2 (66 lines); hunks: -1,12 +1,18; -32,7 +38,7 @@ def _muse_spark_arch_of(hf_config: Any) -> str | None:; symbols: _muse_spark_arch_of, apply_muse_spark_env_defaults, _apply_muse_spark_launch_defaults
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +2/-0 (2 lines); hunks: -22,6 +22,8 @@ The deployment panel can render a complete `docker run` comman...
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -1,4 +1,5 @@
-// Muse Spark Open Deployment recipes select unified KV memory by strategy.
+// Muse Spark Open Deployment recipes omit checkpoint/hardware-derived defaults
+// and select unified KV memory by strategy.
@@ -137,6 +138,7 @@ export const config = {
+            "--no-enable-megamoe-for-layernorm-sp",
@@ -220,8 +222,9 @@ export const config = {
diff -- python/sglang/srt/arg_groups/muse_spark_hook.py
@@ -1,12 +1,18 @@
+import json
-from sglang.srt.arg_groups.overrides import resolving_view
+from sglang.srt.arg_groups.overrides import (
+    declare_resolution,
+    model_config_of,
+    resolving_view,
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -22,6 +22,8 @@ The deployment panel can render a complete `docker run` command for the selected
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +7/-41; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +2/-0
  - runtime: `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +64/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/muse_spark_hook.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46724 - [Perf] [NVIDIA] muse-spark-open: Fuse MoE finalize with the 2shot_push all-reduce

- Link: https://github.com/sgl-project/sglang/pull/46724
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`; associated commits `1c1166ad04b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +504/-134, 899 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +29/-17 (46 lines); hunks: -56,32 +56,43 @@ def __init__(; -92,10 +103,6 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: __init__, uses_one_shot_push, can_fuse, uses_two_shot_push, touching `__init__, uses_one_shot_push, can_fuse`; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +473/-117 (590 lines); hunks: -30,6 +30,7; -104,6 +105,84 @@ def _store_multicast(ptr, a, b, c, d, *, loc=None, ip=None):; symbols: _store_multicast, _peer_store_atom, _peer_load_atom, _local_store_atom, touching `_store_multicast, _peer_store_atom, _peer_load_atom`; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py` modified +2/-0 (2 lines); hunks: -325,6 +325,8 @@ def forward_cute_dsl(; symbols: forward_cute_dsl, touching `forward_cute_dsl`.
- Code diff details:
  - `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +29/-17 (46 lines); hunks: -56,32 +56,43 @@ def __init__(; -92,10 +103,6 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: __init__, uses_one_shot_push, can_fuse, uses_two_shot_push
  - `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +473/-117 (590 lines); hunks: -30,6 +30,7; -104,6 +105,84 @@ def _store_multicast(ptr, a, b, c, d, *, loc=None, ip=None):; symbols: _store_multicast, _peer_store_atom, _peer_load_atom, _local_store_atom
  - `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py` modified +2/-0 (2 lines); hunks: -325,6 +325,8 @@ def forward_cute_dsl(; symbols: forward_cute_dsl
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py
@@ -56,32 +56,43 @@ def __init__(
-        self.max_tokens = min(384, self.slot_bytes // (hidden_dim * 2))
+        self.one_shot_max_tokens = min(384, self.slot_bytes // (hidden_dim * 2))
+        # A 2shot_push slot holds a partial half and a reduced half of an M x H / world slice.
+        # 2-shot also needs every rank to own whole 8-column vectors of H.
+        self.two_shot_max_tokens = (
+            self.slot_bytes * self.world_size // (4 * hidden_dim)
diff -- python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py
@@ -30,6 +30,7 @@
+import math
@@ -104,6 +105,84 @@ def _store_multicast(ptr, a, b, c, d, *, loc=None, ip=None):
+    # =================================================================
+    # Push AR building blocks shared by the one-shot and two-shot exchanges
+    # =================================================================
+    def _peer_store_atom():
diff -- python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py
@@ -325,6 +325,8 @@ def forward_cute_dsl(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +29/-17; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +473/-117; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47619 - [CI] ci: Re-tier CUDA tests across base, extra, nightly, and weekly by importance

- Link: https://github.com/sgl-project/sglang/pull/47619
- Status/date: merged / 2026-11-01
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`; associated commits `fa5580f6d0e9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 136 files, +211/-260, 1479 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7; `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7.
- Code diff details:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_muse_spark_12_b300_pd.py
@@ -24,7 +24,7 @@
-register_cuda_ci(est_time=800, stage="base-c", runner_config="8-gpu-b300")
+register_cuda_ci(est_time=800, stage="extra-b", runner_config="8-gpu-b300")
diff -- test/registered/e2e/models/test_muse_spark_unified_memory.py
@@ -17,7 +17,7 @@
-register_cuda_ci(est_time=800, stage="extra-b", runner_config="8-gpu-b300")
+register_cuda_ci(est_time=800, stage="nightly", runner_config="8-gpu-b300")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1; `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #47782 - [Refactor] kernels: Centralize GPU architecture queries in sglang.kernels.arch

- Link: https://github.com/sgl-project/sglang/pull/47782
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py`, `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual_jit.py`; associated commits `a133231d3140`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +523/-449, 2620 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +2/-6 (8 lines); hunks: -6,6 +6,7; -26,11 +27,6; symbols: _supports_clusters, _jit_module, all_gather_norm_residual_supported, touching `_supports_clusters, _jit_module, all_gather_norm_residual_supported`; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +5/-3 (8 lines); hunks: -34,6 +34,8; -506,10 +508,10 @@ def gather_slices_two_shot(; symbols: gather_slices_two_shot, _get_sm_version, touching `gather_slices_two_shot, _get_sm_version`; `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` modified +2/-6 (8 lines); hunks: -15,6 +15,7; -28,11 +29,6 @@ def _experts_per_cta(tokens: int) -> int:; symbols: _experts_per_cta, _is_sm100_family, router_gemv_cute_eligible, touching `_experts_per_cta, _is_sm100_family, router_gemv_cute_eligible`; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -72,7 +73,7 @@ def gemm_ag_supported(; symbols: gemm_ag_supported, touching `gemm_ag_supported`.
- Code diff details:
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +2/-6 (8 lines); hunks: -6,6 +6,7; -26,11 +27,6; symbols: _supports_clusters, _jit_module, all_gather_norm_residual_supported
  - `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +5/-3 (8 lines); hunks: -34,6 +34,8; -506,10 +508,10 @@ def gather_slices_two_shot(; symbols: gather_slices_two_shot, _get_sm_version
  - `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` modified +2/-6 (8 lines); hunks: -15,6 +15,7; -28,11 +29,6 @@ def _experts_per_cta(tokens: int) -> int:; symbols: _experts_per_cta, _is_sm100_family, router_gemv_cute_eligible
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -72,7 +73,7 @@ def gemm_ag_supported(; symbols: gemm_ag_supported
  - `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual_jit.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -184,7 +185,7 @@ def fused_norm_residual(; symbols: fused_norm_residual
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py
@@ -6,6 +6,7 @@
+from sglang.kernels.arch import current_arch
@@ -26,11 +27,6 @@
-@cache_once
-def _supports_clusters() -> bool:
-    return torch.cuda.get_device_capability()[0] >= 10
@@ -78,7 +74,7 @@ def all_gather_norm_residual_supported(
diff -- python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py
@@ -34,6 +34,8 @@
+from sglang.kernels.arch import current_arch
@@ -506,10 +508,10 @@ def gather_slices_two_shot(
-        if not torch.cuda.is_available():
+        cuda_arch = current_arch().cuda
+        if cuda_arch is None:
-        props = torch.cuda.get_device_properties(device)
diff -- python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py
@@ -15,6 +15,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +2/-6; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +5/-3; `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` modified +2/-6; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +2/-1; `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual_jit.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- Link: https://github.com/sgl-project/sglang/pull/47731
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_spark_omni.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`; associated commits `efdcb420c75e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 597 files, +1964/-2096, 9318 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark_omni.py` modified +3/-5 (8 lines); hunks: -24,11 +24,8; -37,6 +34,7; `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-5 (7 lines); hunks: -19,18 +19,15.
- Code diff details:
  - `python/sglang/srt/models/muse_spark_omni.py` modified +3/-5 (8 lines); hunks: -24,11 +24,8; -37,6 +34,7
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-5 (7 lines); hunks: -19,18 +19,15
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark_omni.py
@@ -24,11 +24,8 @@
-from sglang.srt.managers.schedule_batch import (
-    Modality,
-    MultimodalDataItem,
-    MultimodalInputs,
-)
+from sglang.srt.managers.req_types import MultimodalDataItem
diff -- python/sglang/srt/multimodal/processors/muse_spark_omni.py
@@ -19,18 +19,15 @@
-from sglang.srt.managers.schedule_batch import (
-    Modality,
-    MultimodalDataItem,
-    MultimodalProcessorOutput,
-)
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark_omni.py` modified +3/-5; `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark_omni.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- Link: https://github.com/sgl-project/sglang/pull/47990
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/muse_spark_hook.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`; associated commits `5bffd7427425`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 648 files, +1559/-3192, 13111 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-1 (2 lines); hunks: -33,8 +33,8; `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +3/-6 (9 lines); hunks: -5,15 +5,12.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-1 (2 lines); hunks: -33,8 +33,8
  - `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +3/-6 (9 lines); hunks: -5,15 +5,12
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/muse_spark_omni.py
@@ -33,8 +33,8 @@
+from sglang.srt.utils.hf_transformers import resolve_image_processor_backend
-from sglang.srt.utils.hf_transformers_utils import resolve_image_processor_backend
diff -- python/sglang/srt/arg_groups/muse_spark_hook.py
@@ -5,15 +5,12 @@
-from sglang.srt.arg_groups.overrides import (
-    declare_resolution,
-    model_config_of,
-    resolving_view,
-)
+from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-1; `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +3/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/arg_groups/muse_spark_hook.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47929 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main c5e8b9b3 and revert #47560

- Link: https://github.com/sgl-project/sglang/pull/47929
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `cd41d53d6983`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +5930/-5190, 4465 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +404/-1044 (1448 lines); hunks: -1,36 +1,51; -146,9 +161,9 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +404/-1044 (1448 lines); hunks: -1,36 +1,51; -146,9 +161,9 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,36 +1,51 @@
-// (SemiAnalysisAI/InferenceX main@ea8b34394a60 plus open PRs #4333, #4454, #4595, #4603, #4670), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@c5e8b9b3e9b9 plus open PRs #4603, #4670, #4683, #4695, #4707, #4724, #4725, #4726), with SA-specific settings removed.
- "generatedOn": "2026-10-30",
+ "generatedOn": "2026-11-02",
-  "main": "ea8b34394a603396d681e3c3d466d81cc885779b",
+  "main": "c5e8b9b3e9b90511fa5c7774d83e4663ca4db553",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +404/-1044
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #48087 - [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch

- Link: https://github.com/sgl-project/sglang/pull/48087
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_spark_omni.py`; associated commits `751fa99d7e9e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 134 files, +646/-672, 2382 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark_omni.py` modified +1/-2 (3 lines); hunks: -24,8 +24,7.
- Code diff details:
  - `python/sglang/srt/models/muse_spark_omni.py` modified +1/-2 (3 lines); hunks: -24,8 +24,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark_omni.py
@@ -24,8 +24,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark_omni.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark_omni.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47641 - [Perf] [NVIDIA] moe: One-warp-per-token CUDA MoE router for sigmoid, sqrtsoftplus and softmax routing

- Link: https://github.com/sgl-project/sglang/pull/47641
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`; associated commits `4494d682373e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +1554/-2694, 4446 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +27/-19 (46 lines); hunks: -30,6 +30,10; -754,12 +758,14 @@ def backend_eligible(; symbols: backend_eligible, forward_jit, touching `backend_eligible, forward_jit`; `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +16/-6 (22 lines); hunks: -59,17 +59,27 @@ def test_routing_matches_native(; symbols: test_routing_matches_native, test_jit_routing_is_bitwise_triton, test_jit_routing_matches_triton, _post_expert_reference, touching `test_routing_matches_native, test_jit_routing_is_bitwise_triton, test_jit_routing_matches_triton`.
- Code diff details:
  - `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +27/-19 (46 lines); hunks: -30,6 +30,10; -754,12 +758,14 @@ def backend_eligible(; symbols: backend_eligible, forward_jit
  - `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +16/-6 (22 lines); hunks: -59,17 +59,27 @@ def test_routing_matches_native(; symbols: test_routing_matches_native, test_jit_routing_is_bitwise_triton, test_jit_routing_matches_triton, _post_expert_reference
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/moe/muse_spark_routing.py
@@ -30,6 +30,10 @@
+from sglang.kernels.ops.moe.moe_route_warp import (
+    muse_spark_route_warp,
+    muse_spark_route_warp_covered,
+)
@@ -754,12 +758,14 @@ def backend_eligible(
-        # 128-bit row loads need num_experts % 4; the rest are static_asserts
diff -- test/registered/kernels/ops/moe/test_muse_spark_routing.py
@@ -59,17 +59,27 @@ def test_routing_matches_native(
-def test_jit_routing_is_bitwise_triton(num_tokens):
+@pytest.mark.parametrize(
+    "eps, multiplier, ep_map, padded",
+    [(1e-20, 0.5, False, False), (None, None, False, False), (1e-15, 3.0, True, True)],
+)
+def test_jit_routing_matches_triton(num_tokens, eps, multiplier, ep_map, padded):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +27/-19
  - tests: `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +16/-6
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/moe/test_muse_spark_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48392 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 57116fff

- Link: https://github.com/sgl-project/sglang/pull/48392
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `e0274b7bebc0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +2441/-1411, 5460 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1269/-339 (1608 lines); hunks: -1,51 +1,36; -83,6 +68,14 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1269/-339 (1608 lines); hunks: -1,51 +1,36; -83,6 +68,14 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,51 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@c5e8b9b3e9b9 plus open PRs #4603, #4670, #4683, #4695, #4707, #4724, #4725, #4726), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@57116fff418d plus open PRs #4670, #4673, #4695, #4707, #4757), with SA-specific settings removed.
- "generatedOn": "2026-11-02",
+ "generatedOn": "2026-11-04",
-  "main": "c5e8b9b3e9b90511fa5c7774d83e4663ca4db553",
+  "main": "57116fff418d7bb651567e722907253a12b75a67",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1269/-339
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #47120 - [Fix] multimodal: Preserve strong identities across VLM caches

- Link: https://github.com/sgl-project/sglang/pull/47120
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/muse_spark_omni.py`; associated commits `7828f5670110`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 58 files, +1666/-465, 3449 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +5/-3 (8 lines); hunks: -778,7 +778,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifact...; -823,9 +823,11 @@ async def _process_cached_images(self, image_data, input_te...; symbols: prepare_artifact_batch, _process_cached_images, process_mm_data_async, touching `prepare_artifact_batch, _process_cached_images, process_mm_data_async`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +5/-3 (8 lines); hunks: -778,7 +778,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifact...; -823,9 +823,11 @@ async def _process_cached_images(self, image_data, input_te...; symbols: prepare_artifact_batch, _process_cached_images, process_mm_data_async
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/muse_spark_omni.py
@@ -778,7 +778,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifactInput]):
-                            existing_hash=0, namespace=entry.artifact_key
+                            feature=(feature, token_count), namespace=entry.artifact_key
@@ -823,9 +823,11 @@ async def _process_cached_images(self, image_data, input_text, request_obj):
-        output = self._build_output(input_ids, images, [], [])
+        output = self._build_output(input_ids, images, [], [], transport=False)
-            item.set_hash(artifact.feature_hash)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +5/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/muse_spark_omni.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48053 - [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small

- Link: https://github.com/sgl-project/sglang/pull/48053
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py`, `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`, `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`; associated commits `29e9bbfa856f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 368 files, +387/-379, 3363 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7; `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7; `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7; `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: _routing_op, touching `_routing_op`.
- Code diff details:
  - `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7
  - `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7
  - `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7
  - `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: _routing_op
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py
@@ -7,7 +7,7 @@
-register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
diff -- test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py
@@ -21,7 +21,7 @@
-register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
diff -- test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py
@@ -15,7 +15,7 @@
-register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
diff -- test/registered/kernels/ops/moe/test_muse_spark_routing.py
@@ -10,7 +10,7 @@
-register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
+register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +1/-1; `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +1/-1; `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +1/-1; `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py`, `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`, `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48634 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 2ad2c9f9

- Link: https://github.com/sgl-project/sglang/pull/48634
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `1305b1830a12`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1368/-217, 2085 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-26 (58 lines); hunks: -1,36 +1,46; -707,7 +717,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-26 (58 lines); hunks: -1,36 +1,46; -707,7 +717,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,36 +1,46 @@
-// (SemiAnalysisAI/InferenceX main@57116fff418d plus open PRs #4670, #4673, #4695, #4707, #4757), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@2ad2c9f9794c plus open PRs #4670, #4673, #4695, #4707, #4757, #4787, #4811), with SA-specific settings removed.
- "generatedOn": "2026-11-04",
+ "generatedOn": "2026-11-05",
-  "main": "57116fff418d7bb651567e722907253a12b75a67",
+  "main": "2ad2c9f9794c3274e0ac27aa45756ae993fb8512",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-26
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #48277 - [Doc] cookbook: Add TPU v7 to Muse Spark Open

- Link: https://github.com/sgl-project/sglang/pull/48277
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`; associated commits `5629a8f60d8d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +299/-2, 337 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +75/-1 (76 lines); hunks: -7,9 +7,11; -58,6 +60,7 @@ export const config = {; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +224/-1 (225 lines); hunks: -20,7 +20,7 @@ The deployment panel can render a complete `docker run` comman...; -536,6 +536,229 @@ SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 \.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +75/-1 (76 lines); hunks: -7,9 +7,11; -58,6 +60,7 @@ export const config = {
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +224/-1 (225 lines); hunks: -20,7 +20,7 @@ The deployment panel can render a complete `docker run` comman...; -536,6 +536,229 @@ SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 \
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -7,9 +7,11 @@
-  supportedHardware: ["b300", "gb300", "b200", "h200", "mi355x", "xeon"],
+  supportedHardware: ["b300", "gb300", "b200", "h200", "mi355x", "xeon", "tpu7x"],
+    // SGLang-TorchTPU on one host: 4 chips (8 TensorCores) at --tp-size 8.
+    { id: "tpu7x", label: "TPU v7", vendor: "tpu", vram: "192GB" },
@@ -58,6 +60,7 @@ export const config = {
+    tpu7x: "<public sglang-torchtpu image: TBD>",
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -20,7 +20,7 @@ The deployment panel can render a complete `docker run` command for the selected
-Choose your **Hardware Platform**, **Strategy**, and **Quantization** below. The default is **B300 / Low Latency / NVFP4**. **Low Latency** keeps unified memory disabled; **High T
+Choose your **Hardware Platform**, **Strategy**, and **Quantization** below. The default is **B300 / Low Latency / NVFP4**. **Low Latency** keeps unified memory disabled; **High T
@@ -536,6 +536,229 @@ SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 \
+### TPU v7 deployment measured with SemiAnalysis InferenceX
+<Note>
+**TPU v7 support is not merged yet.** The commands below run on the SGLang-TorchTPU branch [`haolin/ms-v11`](https://github.com/sgl-project/sglang-torchtpu/tree/haolin/ms-v11), wh
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +75/-1; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +224/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #48366 - [Refactor] kernels/diffusion/tests: Prune new dead code and make silently skipped tests run

- Link: https://github.com/sgl-project/sglang/pull/48366
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `python/sglang/srt/models/muse_spark.py`; associated commits `944549cb539f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 431 files, +5583/-13056, 26749 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` modified +5/-4 (9 lines); hunks: -27,9 +27,6; -182,13 +179,17 @@ def _uses_gptq_int4_experts(; symbols: _uses_gptq_int4_experts, _split_bf16_router_supported, _use_split_bf16_router, touching `_uses_gptq_int4_experts, _split_bf16_router_supported, _use_split_bf16_router`; `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +9/-65 (74 lines); hunks: -5,7 +5,7; -40,25 +40,6; symbols: _compute_normalized_scores, _select_expert_and_score, fused_muse_spark_routing_kernel_topk8, fused_muse_spark_routing_kernel, touching `_compute_normalized_scores, _select_expert_and_score, fused_muse_spark_routing_kernel_topk8`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` modified +5/-4 (9 lines); hunks: -27,9 +27,6; -182,13 +179,17 @@ def _uses_gptq_int4_experts(; symbols: _uses_gptq_int4_experts, _split_bf16_router_supported, _use_split_bf16_router
  - `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +9/-65 (74 lines); hunks: -5,7 +5,7; -40,25 +40,6; symbols: _compute_normalized_scores, _select_expert_and_score, fused_muse_spark_routing_kernel_topk8, fused_muse_spark_routing_kernel
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -27,9 +27,6 @@
-from sglang.kernels.ops.gemm.muse_spark_router_gemm import (
-    MAX_TOKENS as ROUTER_GEMM_MAX_TOKENS,
-)
@@ -182,13 +179,17 @@ def _uses_gptq_int4_experts(
+# Decode batches up to this many tokens keep the fp32 router GEMM.
+_FP32_ROUTER_MAX_TOKENS = 8
diff -- python/sglang/kernels/ops/moe/muse_spark_routing.py
@@ -5,7 +5,7 @@
-2. Sigmoid or softmax normalization
+2. Sigmoid normalization
@@ -40,25 +40,6 @@
-@triton.jit
-def _compute_normalized_scores(
-    gating_scores,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +5/-4; `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +9/-65
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark.py`, `python/sglang/kernels/ops/moe/muse_spark_routing.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48758 - [Refactor] utils: Move domain-dependent modules out of `srt.utils`

- Link: https://github.com/sgl-project/sglang/pull/48758
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/muse_spark_hook.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`; associated commits `93cfea6b12a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 185 files, +355/-380, 2976 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-2 (4 lines); hunks: -19,6 +19,8; -33,8 +35,6; `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +1/-1 (2 lines); hunks: -9,8 +9,8.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-2 (4 lines); hunks: -19,6 +19,8; -33,8 +35,6
  - `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +1/-1 (2 lines); hunks: -9,8 +9,8
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/muse_spark_omni.py
@@ -19,6 +19,8 @@
+from sglang.srt.hf_transformers import resolve_image_processor_backend
+from sglang.srt.hf_transformers.common import resolve_runai_obj_uri
@@ -33,8 +35,6 @@
-from sglang.srt.utils.hf_transformers import resolve_image_processor_backend
-from sglang.srt.utils.hf_transformers.common import resolve_runai_obj_uri
diff -- python/sglang/srt/arg_groups/muse_spark_hook.py
@@ -9,8 +9,8 @@
+from sglang.srt.hf_transformers import get_config
-from sglang.srt.utils.hf_transformers import get_config
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-2; `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/arg_groups/muse_spark_hook.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_navit.py`, `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/models/muse_spark_omni.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` modified +3/-2 (5 lines); hunks: -81,6 +81,7; -94,8 +95,8; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-1 (3 lines); hunks: -27,7 +27,8; `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` modified +2/-1 (3 lines); hunks: -22,8 +22,9; symbols: pad_navit_for_unaligned_cpu_tp, touching `pad_navit_for_unaligned_cpu_tp`; `python/sglang/srt/models/muse_spark_omni.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -35,7 +36,7; symbols: _run_dp_sharded_encode, touching `_run_dp_sharded_encode`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` modified +3/-2 (5 lines); hunks: -81,6 +81,7; -94,8 +95,8
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-1 (3 lines); hunks: -27,7 +27,8
  - `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` modified +2/-1 (3 lines); hunks: -22,8 +22,9; symbols: pad_navit_for_unaligned_cpu_tp
  - `python/sglang/srt/models/muse_spark_omni.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -35,7 +36,7; symbols: _run_dp_sharded_encode
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +1/-1 (2 lines); hunks: -35,7 +35,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -81,6 +81,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -94,8 +95,8 @@
-from sglang.srt.utils import add_prefix, is_cpu, use_intel_amx_backend
-from sglang.srt.utils.common import get_device_capability, is_cuda
+from sglang.srt.utils import is_cpu, use_intel_amx_backend
+from sglang.srt.utils.device import get_device_capability, is_cuda
diff -- python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py
@@ -27,7 +27,8 @@
-from sglang.srt.utils.common import next_power_of_2, set_weight_attrs
+from sglang.srt.layers.utils.common import set_weight_attrs
+from sglang.srt.utils.triton_utils import next_power_of_2
diff -- python/sglang/srt/layers/muse_spark/muse_spark_navit.py
@@ -22,8 +22,9 @@
+from sglang.srt.layers.utils.common import add_prefix
-from sglang.srt.utils import add_prefix, is_cpu
+from sglang.srt.utils import is_cpu
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +3/-2; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-1; `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` modified +2/-1; `python/sglang/srt/models/muse_spark_omni.py` modified +2/-1; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_navit.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48857 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main ce35bc93

- Link: https://github.com/sgl-project/sglang/pull/48857
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `d6eb6aa7fe5b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +4890/-2482, 5193 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-34 (53 lines); hunks: -1,47 +1,32; -2207,10 +2192,10 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-34 (53 lines); hunks: -1,47 +1,32; -2207,10 +2192,10 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,47 +1,32 @@
-// (SemiAnalysisAI/InferenceX main@2ad2c9f9794c plus open PRs #4670, #4673, #4695, #4707, #4757, #4787, #4811), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ce35bc935c59 plus open PRs #4757, #4787, #4850, #4853), with SA-specific settings removed.
-  "main": "2ad2c9f9794c3274e0ac27aa45756ae993fb8512",
+  "main": "ce35bc935c592818bb7afd15aeefdf3a45aae799",
-   "4811": {
+   "4853": {
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-34
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #48399 - [Refactor] env: Dispatch on the GPU architecture instead of env vars that restate it

- Link: https://github.com/sgl-project/sglang/pull/48399
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `python/sglang/srt/models/muse_spark.py`; associated commits `27bc1a0615b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 111 files, +494/-717, 3440 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1108,7 +1108,7 @@ def __init__(; symbols: __init__, touching `__init__`; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-1 (1 lines); hunks: -1168,7 +1168,6 @@ export SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1108,7 +1108,7 @@ def __init__(; symbols: __init__
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-1 (1 lines); hunks: -1168,7 +1168,6 @@ export SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -1108,7 +1108,7 @@ def __init__(
-        if is_cuda() and envs.SGLANG_ENABLE_MUSE_SPARK_FINALIZE_AR.get():
+        if is_cuda():
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -1168,7 +1168,6 @@ export SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK
-SGLANG_ENABLE_MUSE_SPARK_FINALIZE_AR=1 \
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +1/-1
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47129 - [Perf] [NVIDIA] muse-spark: Bound B200 projection dispatch and allocator compilation

- Link: https://github.com/sgl-project/sglang/pull/47129
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/srt/models/muse_spark.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`; associated commits `0ced08c3dbaa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +270/-30, 462 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: TestMuseSparkProjectionSupport, setUp, supported, test_b200_tp8_token_and_output_boundaries, touching `TestMuseSparkProjectionSupport, setUp, supported`; `python/sglang/srt/models/muse_spark.py` modified +12/-2 (14 lines); hunks: -549,7 +549,10 @@ def __init__(; -813,7 +816,14 @@ def _forward_experts(; symbols: __init__, _forward_experts, touching `__init__, _forward_experts`; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +7/-0 (7 lines); hunks: -32,6 +32,7; -75,6 +76,12 @@ def gemm_ag_supported(; symbols: gemm_ag_supported, touching `gemm_ag_supported`.
- Code diff details:
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: TestMuseSparkProjectionSupport, setUp, supported, test_b200_tp8_token_and_output_boundaries
  - `python/sglang/srt/models/muse_spark.py` modified +12/-2 (14 lines); hunks: -549,7 +549,10 @@ def __init__(; -813,7 +816,14 @@ def _forward_experts(; symbols: __init__, _forward_experts
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +7/-0 (7 lines); hunks: -32,6 +32,7; -75,6 +76,12 @@ def gemm_ag_supported(; symbols: gemm_ag_supported
- Key code excerpts:

```diff
diff -- test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py
@@ -0,0 +1,83 @@
+"""Keep automatic B200 projection dispatch inside the validated TP8 envelope."""
+import unittest
+from types import SimpleNamespace
+from unittest.mock import Mock, patch
+import torch
+from sglang.kernels.ops.communication import muse_spark_all_gather as gather
diff -- python/sglang/srt/models/muse_spark.py
@@ -549,7 +549,10 @@ def __init__(
-            and torch.cuda.get_device_capability() == (10, 3)
+            and (
+                torch.cuda.get_device_capability() == (10, 3)
+                or (self.tp_size == 8 and torch.cuda.get_device_capability() == (10, 0))
+            )
@@ -813,7 +816,14 @@ def _forward_experts(
diff -- python/sglang/kernels/ops/communication/muse_spark_all_gather.py
@@ -32,6 +32,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` added +83/-0
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +12/-2; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +7/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48638 - [Perf] [NVIDIA] moe: Add an opt-in persistent MXFP4 decode MoE kernel for Kimi-K3.1

- Link: https://github.com/sgl-project/sglang/pull/48638
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh`; associated commits `773fac6d3c31`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +2238/-178, 2713 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` modified +2/-1 (3 lines); hunks: -15,12 +15,13.
- Code diff details:
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` modified +2/-1 (3 lines); hunks: -15,12 +15,13
- Key code excerpts:

```diff
diff -- python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh
@@ -15,12 +15,13 @@
-#include <sgl_kernel/mbarrier.cuh>
+#include <sgl_kernel/ptx/barrier.cuh>
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49087 - [Doc] [AMD] cookbook: Update Muse Spark Open MI355X AgentX recipe to the 1106 image

- Link: https://github.com/sgl-project/sglang/pull/49087
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `391f4e6f1751`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +11/-30, 76 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +11/-30 (41 lines); hunks: -451,9 +451,9 @@ python3 -m dynamo.sglang \; -488,54 +488,35 @@ python -m sglang.launch_server \.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +11/-30 (41 lines); hunks: -451,9 +451,9 @@ python3 -m dynamo.sglang \; -488,54 +488,35 @@ python -m sglang.launch_server \
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -451,9 +451,9 @@ python3 -m dynamo.sglang \
-- **Container image.** `lmsysorg/sglang-rocm:muse-spark-open-1027`.
+- **Container image.** `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106`.
-- **HiCache.** At high concurrency, add one of the TP4 HiCache blocks below instead. Use the 10–24 block through concurrency 24 and the 28–40 block above it. Within each block, se
+- **HiCache.** At high concurrency, add the TP4 HiCache flags below instead. `--hicache-size` is the host tier in GB per rank, so 310 GB needs about 1.24 TB of host memory across
@@ -488,54 +488,35 @@ python -m sglang.launch_server \
-  --prefill-decode-interval 64
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +11/-30
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #49260 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 0d7f94e7

- Link: https://github.com/sgl-project/sglang/pull/49260
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `2f42565fd2cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +835/-529, 3020 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +16/-21 (37 lines); hunks: -1,31 +1,26; -702,7 +697,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +16/-21 (37 lines); hunks: -1,31 +1,26; -702,7 +697,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,31 +1,26 @@
-// (SemiAnalysisAI/InferenceX main@ce35bc935c59 plus open PRs #4757, #4787, #4850, #4853), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@0d7f94e75a41 plus open PRs #4757, #4853, #4893), with SA-specific settings removed.
- "generatedOn": "2026-11-05",
+ "generatedOn": "2026-11-08",
-  "main": "ce35bc935c592818bb7afd15aeefdf3a45aae799",
+  "main": "0d7f94e75a41cb42761b9d5917c2467dc8e0a3b3",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +16/-21
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #48942 - [Refactor] jit: Unify FP32 activation functions in sgl_kernel/activation.cuh

- Link: https://github.com/sgl-project/sglang/pull/48942
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`; associated commits `ff762d62f8d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 37 files, +477/-323, 1723 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +6/-13 (19 lines); hunks: -13,6 +13,7; -29,14 +30,6.
- Code diff details:
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +6/-13 (19 lines); hunks: -13,6 +13,7; -29,14 +30,6
- Key code excerpts:

```diff
diff -- python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh
@@ -13,6 +13,7 @@
+#include <sgl_kernel/activation.cuh>
@@ -29,14 +30,6 @@
-/// \brief sigmoid on an approximate reciprocal (MUFU.RCP). `1.0f / y` lowers
-/// to div.rn.f32, whose out-of-line slow path costs a CALL per element; the
-/// correctly-rounded `__frcp_rn` measured slower still. Error stays within the
-/// 1 bf16 ulp the exp approximation already carries.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +6/-13
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47371 - [Feat] [AMD] muse-spark: Add the ROCm day0 implementation

- Link: https://github.com/sgl-project/sglang/pull/47371
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py`, `python/sglang/kernels/ops/layernorm/_muse_spark_tuning.py`, `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate.py`, `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual.py`, `python/sglang/kernels/ops/moe/muse_spark_routing.py` and 30 files; associated commits `418f4db7debc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 92 files, +18869/-126, 19938 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark_omni.py` modified +22/-0 (22 lines); hunks: -3,6 +3,7; -38,6 +39,8; symbols: _run_dp_sharded_encode, post_load_weights, load_weights, text_weights, touching `_run_dp_sharded_encode, post_load_weights, load_weights`; `python/sglang/srt/models/muse_spark.py` modified +8/-1 (9 lines); hunks: -95,7 +95,7; -1649,6 +1649,13 @@ def post_load_weights(self) -> None:; symbols: post_load_weights, touching `post_load_weights`; `python/sglang/srt/rocm_muse_spark/model.py` added +2246/-0 (2246 lines); hunks: -0,0 +1,2246; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head, _is_rocm, touching `MuseSpark1xLogitsProcessor, __init__, _compute_lm_head`; `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: _EnvFlag, __init__, get, _Envs, touching `_EnvFlag, __init__, get`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark_omni.py` modified +22/-0 (22 lines); hunks: -3,6 +3,7; -38,6 +39,8; symbols: _run_dp_sharded_encode, post_load_weights, load_weights, text_weights
  - `python/sglang/srt/models/muse_spark.py` modified +8/-1 (9 lines); hunks: -95,7 +95,7; -1649,6 +1649,13 @@ def post_load_weights(self) -> None:; symbols: post_load_weights
  - `python/sglang/srt/rocm_muse_spark/model.py` added +2246/-0 (2246 lines); hunks: -0,0 +1,2246; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head, _is_rocm
  - `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: _EnvFlag, __init__, get, _Envs
  - `python/sglang/srt/rocm_muse_spark/muse_moe_triton.py` added +864/-0 (864 lines); hunks: -0,0 +1,864; symbols: _fp4_e2m1_to_f32, fused_moe_gemm_kernel, _splitk_silu_mul_kernel, finalize_norm_weighted_sum_kernel
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark_omni.py
@@ -3,6 +3,7 @@
+import logging
@@ -38,6 +39,8 @@
+logger = logging.getLogger(__name__)
@@ -416,6 +419,14 @@ def post_load_weights(self) -> None:
+        # The released Quark MXFP4 export also carries a second set of multimodal towers
+        # in the pre-release layout -- vision_model.* and modalities.* -- with different
diff -- python/sglang/srt/models/muse_spark.py
@@ -95,7 +95,7 @@
-from sglang.srt.utils import is_cpu, use_intel_amx_backend
+from sglang.srt.utils import is_cpu, is_hip, use_intel_amx_backend
@@ -1649,6 +1649,13 @@ def post_load_weights(self) -> None:
+# Preserve the CUDA implementation and its FlashInfer/JIT optimizations.
+# The independently validated MI355 implementation keeps the fused boundaries,
+# Quark loader, and kernel rounding points that were measured together.
diff -- python/sglang/srt/rocm_muse_spark/model.py
@@ -0,0 +1,2246 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark_omni.py` modified +22/-0; `python/sglang/srt/models/muse_spark.py` modified +8/-1; `python/sglang/srt/rocm_muse_spark/model.py` added +2246/-0; `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` added +899/-0; `python/sglang/srt/rocm_muse_spark/muse_moe_triton.py` added +864/-0; `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` added +436/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark_omni.py`, `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/rocm_muse_spark/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49365 - [Refactor] custom-ar-v2: Single-word push epoch and consume-style pull semaphores

- Link: https://github.com/sgl-project/sglang/pull/49365
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` and 8 files; associated commits `2f209ae03427`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 31 files, +518/-631, 2642 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +0/-4 (4 lines); hunks: -1,7 +1,6; -23,7 +22,6 @@ def setUp(self):; symbols: setUp, supported, test_communicator_and_workspace_fallbacks, touching `setUp, supported, test_communicator_and_workspace_fallbacks`; `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +2/-1 (3 lines); hunks: -107,7 +107,8 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: can_fuse, controller_count, validate, touching `can_fuse, controller_count, validate`; `python/sglang/srt/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1152,7 +1152,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +28/-19 (47 lines); hunks: -82,13 +82,26 @@ def uint32_ptr():; -949,12 +962,11 @@ def kernel(; symbols: uint32_ptr, _commit_epoch, _store_multicast, kernel, touching `uint32_ptr, _commit_epoch, _store_multicast`.
- Code diff details:
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +0/-4 (4 lines); hunks: -1,7 +1,6; -23,7 +22,6 @@ def setUp(self):; symbols: setUp, supported, test_communicator_and_workspace_fallbacks
  - `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +2/-1 (3 lines); hunks: -107,7 +107,8 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: can_fuse, controller_count, validate
  - `python/sglang/srt/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1152,7 +1152,7 @@ def __init__(; symbols: __init__
  - `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +28/-19 (47 lines); hunks: -82,13 +82,26 @@ def uint32_ptr():; -949,12 +962,11 @@ def kernel(; symbols: uint32_ptr, _commit_epoch, _store_multicast, kernel
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +7/-25 (32 lines); hunks: -12,13 +12,12 @@ namespace sglang {; -36,18 +35,6 @@ SGL_DEVICE fp32x2_t fma_pair(fp32x2_t a, fp32x2_t b, fp32x2_t...
- Key code excerpts:

```diff
diff -- test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py
@@ -1,7 +1,6 @@
-from types import SimpleNamespace
@@ -23,7 +22,6 @@ def setUp(self):
-        self.comm.config = SimpleNamespace(num_push_blocks=2)
@@ -75,8 +73,6 @@ def test_communicator_and_workspace_fallbacks(self):
-        with patch.object(self.comm.config, "num_push_blocks", 1):
-            self.assertFalse(self.supported())
diff -- python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py
@@ -107,7 +107,8 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:
-        return self.counter.numel()
+        # The finalize grid width; the phase is one shared word regardless.
+        return self.communicator.config.num_push_blocks
diff -- python/sglang/srt/models/muse_spark.py
@@ -1152,7 +1152,7 @@ def __init__(
-                    < comm._push_counter.numel()
+                    < comm.config.num_push_blocks
diff -- python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +0/-4
  - runtime: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +2/-1; `python/sglang/srt/models/muse_spark.py` modified +1/-1; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +28/-19; `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +7/-25; `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +7/-22; `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +2/-6
- Risk and verification: The selected diff files include tests in `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49787 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main a0f8080c

- Link: https://github.com/sgl-project/sglang/pull/49787
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `b4ef5cc9b52d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1415/-647, 3475 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +45/-29 (74 lines); hunks: -1,26 +1,26; -156,10 +156,10 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +45/-29 (74 lines); hunks: -1,26 +1,26; -156,10 +156,10 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,26 +1,26 @@
-// (SemiAnalysisAI/InferenceX main@0d7f94e75a41 plus open PRs #4757, #4853, #4893), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@a0f8080c4cbc plus open PRs #4853, #4964, #5006), with SA-specific settings removed.
- "generatedOn": "2026-11-08",
+ "generatedOn": "2026-11-10",
-  "main": "0d7f94e75a41cb42761b9d5917c2467dc8e0a3b3",
+  "main": "a0f8080c4cbc0d50a62f08852a27480e30f55d67",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +45/-29
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #49704 - [Perf] [AMD] muse-spark: Prefill and decode optimization

- Link: https://github.com/sgl-project/sglang/pull/49704
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/rocm_muse_spark/attention_kv_write.py`, `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip`, `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py`, `python/sglang/srt/rocm_muse_spark/model.py`, `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` and 7 files; associated commits `e54831471af2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 41 files, +3143/-4165, 8345 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py` modified +37/-19 (56 lines); hunks: -1,4 +1,4; -18,12 +18,14; symbols: _Args, _FillArgs, _hip_lib, _check, touching `_Args, _FillArgs, _hip_lib`; `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip` modified +41/-14 (55 lines); hunks: -1,13 +1,15; -18,7 +20,8; `python/sglang/srt/rocm_muse_spark/router_pooler.py` modified +15/-1 (16 lines); hunks: -34,12 +34,26; symbols: can_share_router_pooler, can_route_fp8_joint, touching `can_share_router_pooler, can_route_fp8_joint`; `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +9/-6 (15 lines); hunks: -22,6 +22,7; -31,13 +32,15 @@ def _has_module(name: str) -> bool:; symbols: _has_module, touching `_has_module`.
- Code diff details:
  - `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py` modified +37/-19 (56 lines); hunks: -1,4 +1,4; -18,12 +18,14; symbols: _Args, _FillArgs, _hip_lib, _check
  - `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip` modified +41/-14 (55 lines); hunks: -1,13 +1,15; -18,7 +20,8
  - `python/sglang/srt/rocm_muse_spark/router_pooler.py` modified +15/-1 (16 lines); hunks: -34,12 +34,26; symbols: can_share_router_pooler, can_route_fp8_joint
  - `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +9/-6 (15 lines); hunks: -22,6 +22,7; -31,13 +32,15 @@ def _has_module(name: str) -> bool:; symbols: _has_module
  - `python/sglang/srt/rocm_muse_spark/model.py` modified +9/-5 (14 lines); hunks: -356,7 +356,7 @@ def _compute_sliding_window(config, layer_idx: int) -> int |...; -394,7 +394,7 @@ def _get_tgemm():; symbols: _compute_sliding_window, _get_tgemm, _aiter_tuned_moe_projections, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/rocm_muse_spark/finalize_allreduce.py
@@ -1,4 +1,4 @@
-"""Muse Spark decode MoE finalize fused with the TP4 all-reduce (MI355X, ``SGLANG_ROCM_MUSE_FINALIZE_AR_PUSH``).
+"""Muse Spark decode MoE finalize fused with the TP4 / TP8 all-reduce (MI355X, ``SGLANG_ROCM_MUSE_FINALIZE_AR_PUSH``).
@@ -18,12 +18,14 @@
+from sglang.srt.distributed.device_communicators.cuda_wrapper import find_loaded_library
-_NR = 4
+_MAX_NR = 8
diff -- python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip
@@ -1,13 +1,15 @@
-// Muse Spark MoE finalize fused with the TP4 all-reduce of its output (gfx950, xGMI peers).
+// Muse Spark MoE finalize fused with the TP4 / TP8 all-reduce of its output (gfx950, xGMI peers).
-// One 256-thread block per token row r of an M-row batch (M a multiple of 4, hidden 4096, top-8):
+// One 256-thread block per token row r of an M-row batch (M a multiple of NR, hidden 4096, top-8):
-//      thread mapping, reduction order and rounding points of aiter's FlyDSL muse_moe_finalize_vector_flydsl;
-//   2. the row's partial goes to its owner rank r / (M / 4), which sums the four partials in the order of aiter's
diff -- python/sglang/srt/rocm_muse_spark/router_pooler.py
@@ -34,12 +34,26 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py` modified +37/-19; `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip` modified +41/-14; `python/sglang/srt/rocm_muse_spark/router_pooler.py` modified +15/-1; `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +9/-6; `python/sglang/srt/rocm_muse_spark/model.py` modified +9/-5; `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py`, `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip`, `python/sglang/srt/rocm_muse_spark/router_pooler.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48947 - [Perf] layernorm_sp: Add --layernorm-sp-min-tokens to run small extend passes replicated

- Link: https://github.com/sgl-project/sglang/pull/48947
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_spark.py`; associated commits `a8ff99485354`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +176/-22, 354 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` modified +10/-6 (16 lines); hunks: -1222,7 +1222,11 @@ def forward(; -1312,15 +1316,15 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` modified +10/-6 (16 lines); hunks: -1222,7 +1222,11 @@ def forward(; -1312,15 +1316,15 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -1222,7 +1222,11 @@ def forward(
-        sp_active = layernorm_sp.runs_sp(forward_batch.forward_mode)
+        # the pass's own rows (the bucket at capture), so --layernorm-sp-min-tokens
+        # decides the entry as maybe_exit_gather decides the exit
+        sp_active = layernorm_sp.runs_sp(
+            forward_batch.forward_mode, hidden_states.shape[0]
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +10/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50081 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main f4c7f821

- Link: https://github.com/sgl-project/sglang/pull/50081
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `3df70c309ba3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +2955/-1046, 2216 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-6 (27 lines); hunks: -1,26 +1,41.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-6 (27 lines); hunks: -1,26 +1,41
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,26 +1,41 @@
-// (SemiAnalysisAI/InferenceX main@a0f8080c4cbc plus open PRs #4853, #4964, #5006), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@f4c7f8211f03 plus open PRs #4853, #4997, #5006, #5021, #5026, #5027), with SA-specific settings removed.
- "generatedOn": "2026-11-10",
+ "generatedOn": "2026-11-12",
-  "main": "a0f8080c4cbc0d50a62f08852a27480e30f55d67",
+  "main": "f4c7f8211f03cffc93cd608c1d418bd0026be401",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-6
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #50289 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 8f29d8dc

- Link: https://github.com/sgl-project/sglang/pull/50289
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `6d2d13a1c457`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +471/-300, 1687 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +182/-29 (211 lines); hunks: -1,41 +1,41; -689,7 +689,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +182/-29 (211 lines); hunks: -1,41 +1,41; -689,7 +689,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,41 +1,41 @@
-// (SemiAnalysisAI/InferenceX main@f4c7f8211f03 plus open PRs #4853, #4997, #5006, #5021, #5026, #5027), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@8f29d8dc1232 plus open PRs #4853, #5021, #5026, #5027, #5059, #5063), with SA-specific settings removed.
- "generatedOn": "2026-11-12",
+ "generatedOn": "2026-11-13",
-  "main": "f4c7f8211f03cffc93cd608c1d418bd0026be401",
+  "main": "8f29d8dc12329bb30a0300cd1c31f4e4cc2a19e4",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +182/-29
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #49382 - [Refactor] custom-ar-v2: Share one symmetric workspace per group

- Link: https://github.com/sgl-project/sglang/pull/49382
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py`, `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`, `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py`, `python/sglang/srt/models/muse_spark.py` and 6 files; associated commits `410e64bb847a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +1463/-879, 3831 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +85/-47 (132 lines); hunks: -1,80 +1,117; -84,8 +121,8 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: FinalizePushWorkspace, __init__, slot_bytes, _slot_stride_bytes, touching `FinalizePushWorkspace, __init__, slot_bytes`; `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` modified +59/-17 (76 lines); hunks: -4,8 +4,8; -20,33 +20,75; symbols: reserve_projection_workspace, muse_workspace, gemm_local, touching `reserve_projection_workspace, muse_workspace, gemm_local`; `python/sglang/srt/models/muse_spark.py` modified +21/-20 (41 lines); hunks: -50,6 +50,7; -554,10 +555,7 @@ def __init__(; symbols: __init__, _reduce_and_unpool, _forward_experts, forward, touching `__init__, _reduce_and_unpool, _forward_experts`; `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +11/-10 (21 lines); hunks: -1,13 +1,14; -17,11 +18,10; symbols: TestMuseSparkProjectionSupport, setUp, supported, test_dtype_shape_and_layout_fallbacks, touching `TestMuseSparkProjectionSupport, setUp, supported`.
- Code diff details:
  - `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +85/-47 (132 lines); hunks: -1,80 +1,117; -84,8 +121,8 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: FinalizePushWorkspace, __init__, slot_bytes, _slot_stride_bytes
  - `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` modified +59/-17 (76 lines); hunks: -4,8 +4,8; -20,33 +20,75; symbols: reserve_projection_workspace, muse_workspace, gemm_local
  - `python/sglang/srt/models/muse_spark.py` modified +21/-20 (41 lines); hunks: -50,6 +50,7; -554,10 +555,7 @@ def __init__(; symbols: __init__, _reduce_and_unpool, _forward_experts, forward
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +11/-10 (21 lines); hunks: -1,13 +1,14; -17,11 +18,10; symbols: TestMuseSparkProjectionSupport, setUp, supported, test_dtype_shape_and_layout_fallbacks
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +9/-18 (27 lines); hunks: -1,7 +1,7; -27,8 +27,8; symbols: _jit_module, gemm_ag_supported, all_gather
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py
@@ -1,80 +1,117 @@
-"""Borrowed CustomAllReduceV2 push buffers for the fused Muse Spark MoE finalize + all-reduce.
+"""TP symmetric-workspace push slots for the fused Muse Spark MoE finalize + all-reduce.
+from __future__ import annotations
+from functools import cached_property
+from typing import TYPE_CHECKING, Optional
+if TYPE_CHECKING:
diff -- python/sglang/srt/layers/communication/muse_spark_gemm_ag.py
@@ -4,8 +4,8 @@
-slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
-full rows together. Any TP world size; needs the plane's multicast mapping.
+slice into every peer's push slots of the TP symmetric workspace and Lamport-spins
+the full rows together. Any TP world size; needs the plane's multicast mapping.
@@ -20,33 +20,75 @@
-    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
diff -- python/sglang/srt/models/muse_spark.py
@@ -50,6 +50,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +85/-47; `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` modified +59/-17; `python/sglang/srt/models/muse_spark.py` modified +21/-20; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +9/-18; `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +7/-12
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +11/-10
- Risk and verification: The selected diff files include tests in `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50510 - [CI] disaggregation: Drop sglang-router from CUDA CI and the NPU PD tests

- Link: https://github.com/sgl-project/sglang/pull/50510
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`; associated commits `fdd71fe520da`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +15/-480, 568 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +0/-1 (1 lines); hunks: -112,7 +112,6 @@ def tearDownClass(cls):; symbols: tearDownClass, flush_cache_for_spec_benchmark, touching `tearDownClass, flush_cache_for_spec_benchmark`.
- Code diff details:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +0/-1 (1 lines); hunks: -112,7 +112,6 @@ def tearDownClass(cls):; symbols: tearDownClass, flush_cache_for_spec_benchmark
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_muse_spark_12_b300_pd.py
@@ -112,7 +112,6 @@ def tearDownClass(cls):
-        # The mini-LB does not expose flush_cache. Clear both worker caches.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +0/-1
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50671 - [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router

- Link: https://github.com/sgl-project/sglang/pull/50671
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`; associated commits `b947a615f62b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 170 files, +2180/-4980, 7906 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4 (8 lines); hunks: -190,10 +190,10 @@ export const config = {; `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-18 (36 lines); hunks: -853,8 +853,8 @@ export const agentx = {; -1006,8 +1006,8 @@ export const agentx = {; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +7/-7 (14 lines); hunks: -43,7 +43,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -1100,16 +1100,16 @@ CUDA_VISIBLE_DEVICES=4,5,6,7 sglang serve \; `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results, touching `_start_sidecar_server, _add_metrics_routes, metrics_handler`.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4 (8 lines); hunks: -190,10 +190,10 @@ export const config = {
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-18 (36 lines); hunks: -853,8 +853,8 @@ export const agentx = {; -1006,8 +1006,8 @@ export const agentx = {
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +7/-7 (14 lines); hunks: -43,7 +43,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -1100,16 +1100,16 @@ CUDA_VISIBLE_DEVICES=4,5,6,7 sglang serve \
  - `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results
  - `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -190,10 +190,10 @@ export const config = {
-`sglang-router launch \\
-  --pd-disaggregation \\
-  --prefill http://<prefill-host>:{{PREFILL_PORT}} 8998 \\
-  --decode http://<decode-host>:{{DECODE_PORT}} \\
+`sgl-router \\
+  --model-id {{MODEL_NAME}} \\
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -853,8 +853,8 @@ export const agentx = {
-       "kind": "sglang-router",
-       "cmd": "python3 -m sglang_router.launch_router",
+       "kind": "sgl-router",
+       "cmd": "sgl-router",
@@ -1006,8 +1006,8 @@ export const agentx = {
-       "kind": "sglang-router",
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -43,7 +43,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4; `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-18; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +7/-7
  - runtime: `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271; `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38; `python/sglang/srt/entrypoints/engine.py` modified +2/-22; `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1; `python/sglang/srt/entrypoints/server_utils.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/entrypoints/grpc_server.py`, `python/sglang/srt/entrypoints/openai/protocol.py`, `python/sglang/srt/entrypoints/engine.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50766 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 8ab57a81

- Link: https://github.com/sgl-project/sglang/pull/50766
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `e0cf330b24e9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +504/-1082, 2635 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-23 (41 lines); hunks: -1,41 +1,36; -160,7 +155,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-23 (41 lines); hunks: -1,41 +1,36; -160,7 +155,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,41 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@8f29d8dc1232 plus open PRs #4853, #5021, #5026, #5027, #5059, #5063), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@8ab57a81f9e6 plus open PRs #4853, #5026, #5059, #5063, #5065), with SA-specific settings removed.
- "generatedOn": "2026-11-13",
+ "generatedOn": "2026-11-16",
-  "main": "8f29d8dc12329bb30a0300cd1c31f4e4cc2a19e4",
+  "main": "8ab57a81f9e655985b7e4df639c357e3b6462593",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-23
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #50764 - [Refactor] comm: Route the remaining inline Lamport markers through LamportTrait

- Link: https://github.com/sgl-project/sglang/pull/50764
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`; associated commits `a0d169e8d083`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +10/-23, 101 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +4/-13 (17 lines); hunks: -26,6 +26,7 @@ struct Params {; -42,22 +43,12 @@ SGL_DEVICE void push_local_slice(const Params& params, uint3...; `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +3/-9 (12 lines); hunks: -26,6 +26,7 @@ using device::distributed::EpochCounter;; -58,13 +59,7 @@ __global__ __launch_bounds__(kBlock) void all_gather_kernel(c....
- Code diff details:
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +4/-13 (17 lines); hunks: -26,6 +26,7 @@ struct Params {; -42,22 +43,12 @@ SGL_DEVICE void push_local_slice(const Params& params, uint3...
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +3/-9 (12 lines); hunks: -26,6 +26,7 @@ using device::distributed::EpochCounter;; -58,13 +59,7 @@ __global__ __launch_bounds__(kBlock) void all_gather_kernel(c...
- Key code excerpts:

```diff
diff -- python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh
@@ -26,6 +26,7 @@ struct Params {
+using Lamport = device::distributed::LamportTrait<bf16_t, kVec, /*kAtom=*/4>;
@@ -42,22 +43,12 @@ SGL_DEVICE void push_local_slice(const Params& params, uint32_t half_off) {
-    uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
-#pragma unroll
-    for (uint32_t j = 0; j < 4; ++j) {
-      if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
diff -- python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh
@@ -26,6 +26,7 @@ using device::distributed::EpochCounter;
+using Lamport = device::distributed::LamportTrait<bf16_t, kVec, /*kAtom=*/4>;
@@ -58,13 +59,7 @@ __global__ __launch_bounds__(kBlock) void all_gather_kernel(const __grid_constan
-    // +0.0 is the "not arrived" marker; -0.0 is numerically identical
-    uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
-#pragma unroll
-    for (uint32_t j = 0; j < 4; ++j) {
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +4/-13; `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +3/-9
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50747 - [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX Muse Spark Open MXFP4 DFlash2 curve on MI35x

- Link: https://github.com/sgl-project/sglang/pull/50747
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`; associated commits `4009bc1be59f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +154/-0, 166 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: TestMuseSparkAgentXMI35x, test_agentx_point, touching `TestMuseSparkAgentXMI35x, test_agentx_point`.
- Code diff details:
  - `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: TestMuseSparkAgentXMI35x, test_agentx_point
- Key code excerpts:

```diff
diff -- test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py
@@ -0,0 +1,48 @@
+"""MI35x InferenceX AgentX curve for Muse Spark Open 816B MXFP4 with DFlash2
+speculative decoding, one point per run.
+Runs the point AGENTX_POINT (``tp8-c6``, ``tp4-c28``, ...) of InferenceX's
+``musespark-fp4-mi355x-sglang-agentic-dflash`` row against this checkout; see
+``sglang.test.agentx_common``. The row has two arms: TP8/EP8 on GPU KV (c6 and
+c10 with the AMD monokernel) and TP4/EP4 with HiCache host-DRAM offload. Both
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` added +48/-0
- Risk and verification: The selected diff files include tests in `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50874 - [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check

- Link: https://github.com/sgl-project/sglang/pull/50874
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`; associated commits `31e55a512052`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 972 files, +2408/-5845, 18337 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +4/-2 (6 lines); hunks: -13,7 +13,7; -27,7 +27,9; `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py` modified +2/-2 (4 lines); hunks: -19,7 +19,7; -41,7 +41,7; `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:.
- Code diff details:
  - `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +4/-2 (6 lines); hunks: -13,7 +13,7; -27,7 +27,9
  - `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py` modified +2/-2 (4 lines); hunks: -19,7 +19,7; -41,7 +41,7
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:
- Key code excerpts:

```diff
diff -- test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py
@@ -13,7 +13,7 @@
-Registry: nightly-perf-8-gpu-mi35x-muse-spark-agentx suite
+Registry: nightly-perf-test-8-gpu-amd-mi35x-muse-spark-agentx suite
@@ -27,7 +27,9 @@
-    est_time=9000, suite="nightly-perf-8-gpu-mi35x-muse-spark-agentx", nightly=True
+    est_time=9000,
+    suite="nightly-perf-test-8-gpu-amd-mi35x-muse-spark-agentx",
diff -- test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py
@@ -19,7 +19,7 @@
-Registry: nightly-amd-accuracy-8-gpu-mi35x-muse-spark suite
+Registry: nightly-accuracy-test-8-gpu-amd-mi35x-muse-spark suite
@@ -41,7 +41,7 @@
-    suite="nightly-amd-accuracy-8-gpu-mi35x-muse-spark",
+    suite="nightly-accuracy-test-8-gpu-amd-mi35x-muse-spark",
diff -- .github/workflows/pr-test-multimodal-gen.yml
@@ -77,7 +77,8 @@ jobs:
-      runner_config: diffusion-1-gpu-h100
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +4/-2; `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py` modified +2/-2
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9
- Risk and verification: The selected diff files include tests in `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51116 - [Refactor] muse-spark: Delete unreachable kernels and dispatch modes

- Link: https://github.com/sgl-project/sglang/pull/51116
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `python/sglang/srt/rocm_muse_spark/base_fused_op.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`; associated commits `add961dab2c0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +7/-330, 427 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +0/-134 (134 lines); hunks: -399,92 +399,6 @@ def fused_muse_spark_routing_kernel(; -614,54 +528,6 @@ def pack_topk_ids_native(; symbols: fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, pack_topk_ids_native, fused_muse_spark_routing_hip_op, touching `fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, pack_topk_ids_native`; `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +0/-134 (134 lines); hunks: -401,92 +401,6 @@ def fused_muse_spark_routing_kernel(; -601,54 +515,6 @@ def fused_muse_spark_routing_op(; symbols: fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, fused_muse_spark_routing_op, fused_muse_spark_routing_hip_op, touching `fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, fused_muse_spark_routing_op`; `python/sglang/srt/rocm_muse_spark/base_fused_op.py` modified +7/-55 (62 lines); hunks: -22,20 +22,6; -44,21 +30,13 @@ class FusedOpBackend(Enum):; symbols: set_fused_op_mode, get_fused_op_mode, FusedOpBackend, _is_hip, touching `set_fused_op_mode, get_fused_op_mode, FusedOpBackend`.
- Code diff details:
  - `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +0/-134 (134 lines); hunks: -399,92 +399,6 @@ def fused_muse_spark_routing_kernel(; -614,54 +528,6 @@ def pack_topk_ids_native(; symbols: fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, pack_topk_ids_native, fused_muse_spark_routing_hip_op
  - `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +0/-134 (134 lines); hunks: -401,92 +401,6 @@ def fused_muse_spark_routing_kernel(; -601,54 +515,6 @@ def fused_muse_spark_routing_op(; symbols: fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, fused_muse_spark_routing_op, fused_muse_spark_routing_hip_op
  - `python/sglang/srt/rocm_muse_spark/base_fused_op.py` modified +7/-55 (62 lines); hunks: -22,20 +22,6; -44,21 +30,13 @@ class FusedOpBackend(Enum):; symbols: set_fused_op_mode, get_fused_op_mode, FusedOpBackend, _is_hip
- Key code excerpts:

```diff
diff -- python/sglang/kernels/ops/moe/muse_spark_routing.py
@@ -399,92 +399,6 @@ def fused_muse_spark_routing_kernel(
-# =============================================================================
-# AMD (gfx950 / CDNA4) optimized kernel
-# =============================================================================
-@triton.jit
-def fused_muse_spark_routing_kernel_hip_tile(
-    gating_output_ptr,
diff -- python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py
@@ -401,92 +401,6 @@ def fused_muse_spark_routing_kernel(
-# =============================================================================
-# AMD (gfx950 / CDNA4) optimized kernel
-# =============================================================================
-@triton.jit
-def fused_muse_spark_routing_kernel_hip_tile(
-    gating_output_ptr,
diff -- python/sglang/srt/rocm_muse_spark/base_fused_op.py
@@ -22,20 +22,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +0/-134; `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +0/-134; `python/sglang/srt/rocm_muse_spark/base_fused_op.py` modified +7/-55
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`, `python/sglang/srt/rocm_muse_spark/base_fused_op.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49749 - [CI] [AMD] muse-spark: Add a MI35x nightly MMMU accuracy gate

- Link: https://github.com/sgl-project/sglang/pull/49749
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py`; associated commits `dd7daa931174`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +168/-0, 190 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py` added +153/-0 (153 lines); hunks: -0,0 +1,153; symbols: TestMuseSparkMXFP4MMMUEvalMI35x, test_muse_spark_mxfp4_mmmu_accuracy, touching `TestMuseSparkMXFP4MMMUEvalMI35x, test_muse_spark_mxfp4_mmmu_accuracy`.
- Code diff details:
  - `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py` added +153/-0 (153 lines); hunks: -0,0 +1,153; symbols: TestMuseSparkMXFP4MMMUEvalMI35x, test_muse_spark_mxfp4_mmmu_accuracy
- Key code excerpts:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py
@@ -0,0 +1,153 @@
+"""MI35x Muse Spark Open MXFP4 MMMU Accuracy Evaluation Test (8-GPU)
+Gates the image path of amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 on MI35x
+(gfx950). Muse Spark Open is multimodal, and the GSM8K nightly
+(test_muse_spark_mxfp4_eval_mi35x.py) only sends text, so the vision encoder
+and the image-embedding path through the ROCm model (rocm_muse_spark) have no
+other coverage on AMD.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py` added +153/-0
- Risk and verification: The selected diff files include tests in `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51074 - [Refactor] server_args: Remove deprecated flags, choice values and environment variables

- Link: https://github.com/sgl-project/sglang/pull/51074
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`; associated commits `7946e589c54d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 392 files, +1478/-2385, 10590 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-2 (3 lines); hunks: -19,7 +19,6; -447,7 +446,7 @@ def _load_video_processor_config(; symbols: _load_video_processor_config, make_preprocess_config, touching `_load_video_processor_config, make_preprocess_config`; `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +2/-25 (27 lines); hunks: -22,35 +22,12; -699,7 +676,7 @@ def forward_native(; symbols: _EnvFlag, __init__, get, _Envs, touching `_EnvFlag, __init__, get`; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1 (2 lines); hunks: -485,7 +485,7 @@ python -m sglang.launch_server \.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-2 (3 lines); hunks: -19,7 +19,6; -447,7 +446,7 @@ def _load_video_processor_config(; symbols: _load_video_processor_config, make_preprocess_config
  - `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +2/-25 (27 lines); hunks: -22,35 +22,12; -699,7 +676,7 @@ def forward_native(; symbols: _EnvFlag, __init__, get, _Envs
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1 (2 lines); hunks: -485,7 +485,7 @@ python -m sglang.launch_server \
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/muse_spark_omni.py
@@ -19,7 +19,6 @@
-from sglang.srt.hf_transformers import resolve_image_processor_backend
@@ -447,7 +446,7 @@ def _load_video_processor_config(
-        use_rust_resize=resolve_image_processor_backend(get_mm()) != "pil",
+        use_rust_resize=get_mm().image_processor_backend != "pil",
diff -- python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py
@@ -22,35 +22,12 @@
+from sglang.srt.environ import envs
-class _EnvFlag:
-    """Minimal environment-variable flag reader: these three names are
-    the only ones this module reads."""
-    def __init__(self, name: str) -> None:
-        self._name = name
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -485,7 +485,7 @@ python -m sglang.launch_server \
-  --monokernel-backend amd \
+  --enable-amd-monokernel \
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-2; `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +2/-25
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50707 - [Feat] [AMD] muse-spark: Add gfx1250 support

- Link: https://github.com/sgl-project/sglang/pull/50707
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv`, `python/sglang/srt/rocm_muse_spark/expert_placement.py`, `python/sglang/srt/rocm_muse_spark/fused_norm_gate.py`, `python/sglang/srt/rocm_muse_spark/fused_op_tuning.py`, `python/sglang/srt/rocm_muse_spark/model.py` and 10 files; associated commits `da395ae0913a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +8038/-178, 5890 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv` added +14/-0 (14 lines); hunks: -0,0 +1,14; `python/sglang/srt/rocm_muse_spark/sequence_parallel.py` modified +576/-20 (596 lines); hunks: -13,15 +13,25; -32,6 +42,7; symbols: SPShape, sp_shape, sp_shard, touching `SPShape, sp_shape, sp_shard`; `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +410/-0 (410 lines); hunks: -14,6 +14,7; -42,13 +43,42 @@ def _has_module(name: str) -> bool:; symbols: _has_module, _is_gfx1250, run_a4w4, prepare_gfx1250_a8w4_weights, touching `_has_module, _is_gfx1250, run_a4w4`; `python/sglang/srt/rocm_muse_spark/model.py` modified +293/-48 (341 lines); hunks: -13,6 +13,7; -73,21 +74,26; symbols: _compute_lm_head, _compute_sliding_window, _prefill_tuned_gemms, _per_head_norm, touching `_compute_lm_head, _compute_sliding_window, _prefill_tuned_gemms`.
- Code diff details:
  - `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv` added +14/-0 (14 lines); hunks: -0,0 +1,14
  - `python/sglang/srt/rocm_muse_spark/sequence_parallel.py` modified +576/-20 (596 lines); hunks: -13,15 +13,25; -32,6 +42,7; symbols: SPShape, sp_shape, sp_shard
  - `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +410/-0 (410 lines); hunks: -14,6 +14,7; -42,13 +43,42 @@ def _has_module(name: str) -> bool:; symbols: _has_module, _is_gfx1250, run_a4w4, prepare_gfx1250_a8w4_weights
  - `python/sglang/srt/rocm_muse_spark/model.py` modified +293/-48 (341 lines); hunks: -13,6 +13,7; -73,21 +74,26; symbols: _compute_lm_head, _compute_sliding_window, _prefill_tuned_gemms, _per_head_norm
  - `python/sglang/srt/rocm_muse_spark/expert_placement.py` added +272/-0 (272 lines); hunks: -0,0 +1,272; symbols: plan_swaps, plan_swaps_joint, _source_slots, _move_experts
- Key code excerpts:

```diff
diff -- python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv
@@ -0,0 +1,14 @@
+gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,ep_fused,q_type,use_g1u1,doweight_stage1,tile_m,tile_n,tile_k,tile_m2,tile_n2,tile_k2,m_warp,n_
+gfx1250,,1,4096,4096,32,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float4_e2m1fn_x2,0,QuantType.per_1x32,1,0,16,256,256,16,128,256,1,4,1,4,3,3,1,1,0,-1,-1,-1,-
+gfx1250,,2,4096,4096,32,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float4_e2m1fn_x2,0,QuantType.per_1x32,1,0,16,256,256,16,256,256,1,4,1,2,4,3,1,1,0,-1,-1,-1,-
+gfx1250,,4,4096,4096,32,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float4_e2m1fn_x2,0,QuantType.per_1x32,1,0,16,256,256,16,128,256,1,2,1,2,3,3,1,1,0,-1,-1,-1,-
+gfx1250,,8,4096,4096,32,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float4_e2m1fn_x2,0,QuantType.per_1x32,1,0,16,128,256,16,128,256,1,2,1,2,2,3,1,1,0,-1,-1,-1,-
+gfx1250,,16,4096,4096,32,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float4_e2m1fn_x2,0,QuantType.per_1x32,1,0,16,256,128,16,256,128,1,2,1,2,3,3,1,1,0,-1,-1,-1,
diff -- python/sglang/srt/rocm_muse_spark/sequence_parallel.py
@@ -13,15 +13,25 @@
+Target-verify batches of at least ``VERIFY_SP_MIN_ROWS`` rows (``SGLANG_ROCM_MUSE_VERIFY_SP``) shard the stream the same
+way, so the replicated boundary norms, joint router / pooler and unpooler run on 1/TP of the rows; attention gathers
+its input and reduce-scatters its output (no Ulysses: decode reads each weight once), and every collective runs on
+the carv2 push plane (Lamport, CUDA-graph capturable) instead of the two all-reduces per layer.
+import functools
+import logging
diff -- python/sglang/srt/rocm_muse_spark/mxfp4_moe.py
@@ -14,6 +14,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv` added +14/-0; `python/sglang/srt/rocm_muse_spark/sequence_parallel.py` modified +576/-20; `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +410/-0; `python/sglang/srt/rocm_muse_spark/model.py` modified +293/-48; `python/sglang/srt/rocm_muse_spark/expert_placement.py` added +272/-0; `python/sglang/srt/rocm_muse_spark/muse_moe_triton.py` modified +132/-27
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv`, `python/sglang/srt/rocm_muse_spark/sequence_parallel.py`, `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- Link: https://github.com/sgl-project/sglang/pull/50106
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json`; associated commits `b1970bc473cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 139 files, +1357/-137, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json` added +12/-0 (12 lines); hunks: -0,0 +1,12; `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json` added +8/-0 (8 lines); hunks: -0,0 +1,8; `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json` added +4/-0 (4 lines); hunks: -0,0 +1,4.
- Code diff details:
  - `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json` added +12/-0 (12 lines); hunks: -0,0 +1,12
  - `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json` added +8/-0 (8 lines); hunks: -0,0 +1,8
  - `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json` added +4/-0 (4 lines); hunks: -0,0 +1,4
- Key code excerpts:

```diff
diff -- python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json
@@ -0,0 +1,12 @@
+[
+  {"hw":"b300","mode":"low-latency","verified":"verified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen#hw=b300&strategy=low-latency&q
+  {"hw":"b300","mode":"high-throughput","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen#hw=b300&strategy=high-th
+  {"hw":"gb300","mode":"low-latency","verified":"verified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen#hw=gb300&strategy=low-latency
+  {"hw":"gb300","mode":"high-throughput","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen#hw=gb300&strategy=high-
+  {"hw":"b200","mode":"low-latency","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen#hw=b200&strategy=low-latency
diff -- python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json
@@ -0,0 +1,8 @@
+[
+  {"hw":"b300","mode":"low-latency","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen#hw=b300&strategy=low-latency
+  {"hw":"b300","mode":"high-throughput","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen#hw=b300&strategy=high-th
+  {"hw":"b200","mode":"low-latency","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen#hw=b200&strategy=low-latency
+  {"hw":"b200","mode":"high-throughput","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen#hw=b200&strategy=high-th
+  {"hw":"mi355x","mode":"low-latency","verified":"unverified","gpus":8,"env":{"SGLANG_USE_AITER":"1","SGLANG_USE_AITER_UNIFIED_ATTN":"1","MUSE_MOE_BACKEND":"flydsl"},"url":"https:
diff -- python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json
@@ -0,0 +1,4 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json` added +12/-0; `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json` added +8/-0; `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json` added +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json`, `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51504 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main df623226

- Link: https://github.com/sgl-project/sglang/pull/51504
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `b6d4389a7797`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +951/-644, 3042 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-24 (43 lines); hunks: -1,36 +1,31; -688,7 +683,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-24 (43 lines); hunks: -1,36 +1,31; -688,7 +683,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,36 +1,31 @@
-// (SemiAnalysisAI/InferenceX main@8ab57a81f9e6 plus open PRs #4853, #5026, #5059, #5063, #5065), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@df623226b122 plus open PRs #4853, #5063, #5065, #5137), with SA-specific settings removed.
- "generatedOn": "2026-11-16",
+ "generatedOn": "2026-11-18",
-  "main": "8ab57a81f9e655985b7e4df639c357e3b6462593",
+  "main": "df623226b1225bbb8070ac167ec969b07a65a000",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-24
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #49216 - [Fix] muse-spark: Honor decrypted config in architecture probe

- Link: https://github.com/sgl-project/sglang/pull/49216
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/muse_spark_hook.py`; associated commits `561329a0e669`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-0, 16 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +4/-0 (4 lines); hunks: -43,11 +43,15 @@ def apply_muse_spark_env_defaults(server_args: Any) -> None:; symbols: apply_muse_spark_env_defaults, touching `apply_muse_spark_env_defaults`.
- Code diff details:
  - `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +4/-0 (4 lines); hunks: -43,11 +43,15 @@ def apply_muse_spark_env_defaults(server_args: Any) -> None:; symbols: apply_muse_spark_env_defaults
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/muse_spark_hook.py
@@ -43,11 +43,15 @@ def apply_muse_spark_env_defaults(server_args: Any) -> None:
+    config_kwargs = {}
+    if cfg.decrypted_config_file and cfg.decrypted_config_file.strip():
+        config_kwargs["_configuration_file"] = cfg.decrypted_config_file.strip()
+        **config_kwargs,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/muse_spark_hook.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50354 - [Feat] [AMD] tlx: Add the vendored gfx950 TLX GEMM and Muse MoE kernels on stock Triton via uTLX

- Link: https://github.com/sgl-project/sglang/pull/50354
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py`, `python/sglang/srt/rocm_muse_spark/model.py`; associated commits `2ff46c5979d1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +30098/-28, 3113 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/rocm_muse_spark/model.py` modified +119/-25 (144 lines); hunks: -3,7 +3,8; -49,12 +50,16; symbols: _is_rocm, _moe_backend, _want_triton_moe, _want_fused_moe, touching `_is_rocm, _moe_backend, _want_triton_moe`; `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py` modified +33/-0 (33 lines); hunks: -18,6 +18,7; -27,6 +28,8; symbols: _fused_norm_residual_config, forward_triton, touching `_fused_norm_residual_config, forward_triton`.
- Code diff details:
  - `python/sglang/srt/rocm_muse_spark/model.py` modified +119/-25 (144 lines); hunks: -3,7 +3,8; -49,12 +50,16; symbols: _is_rocm, _moe_backend, _want_triton_moe, _want_fused_moe
  - `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py` modified +33/-0 (33 lines); hunks: -18,6 +18,7; -27,6 +28,8; symbols: _fused_norm_residual_config, forward_triton
- Key code excerpts:

```diff
diff -- python/sglang/srt/rocm_muse_spark/model.py
@@ -3,7 +3,8 @@
-``ops/muse_moe_flydsl.py`` when ``MUSE_MOE_BACKEND=flydsl``).
+``ops/muse_moe_flydsl.py`` when ``MUSE_MOE_BACKEND=flydsl``, or the vendored
+``tlx.ops.moe`` in ``sglang.kernels.ops.moe.tlx`` when ``MUSE_MOE_BACKEND=tlx``).
@@ -49,12 +50,16 @@
+    router_gemm_tlx,
+    router_gemm_tlx_supported,
diff -- python/sglang/srt/rocm_muse_spark/fused_norm_residual.py
@@ -18,6 +18,7 @@
+from sglang.srt.environ import envs
@@ -27,6 +28,8 @@
+_USE_TLX_BOUNDARY_NORM = envs.SGLANG_USE_TLX_BOUNDARY_NORM.get()
@@ -311,6 +314,36 @@ def forward_triton(
+        if (
+            _USE_TLX_BOUNDARY_NORM
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/rocm_muse_spark/model.py` modified +119/-25; `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py` modified +33/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/rocm_muse_spark/model.py`, `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50065 - [Feat] muse_spark: Support expert TP (`--ep-size 1`) for NVFP4 checkpoints

- Link: https://github.com/sgl-project/sglang/pull/50065
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/srt/models/muse_spark.py`, `test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py`; associated commits `1b85fbdb4ea3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +277/-8, 427 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +82/-0 (82 lines); hunks: -26,9 +26,11; -96,6 +98,7 @@ def __init__(; symbols: __init__, _forward_marlin, forward, touching `__init__, _forward_marlin, forward`; `python/sglang/srt/models/muse_spark.py` modified +61/-8 (69 lines); hunks: -480,15 +480,28 @@ def __init__(; -597,18 +610,21 @@ def __init__(; symbols: __init__, _copy_expert_stack, _shard_expert_intermediate, touching `__init__, _copy_expert_stack, _shard_expert_intermediate`; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +28/-0 (28 lines); hunks: -25,6 +25,7; -101,8 +102,12 @@ def __init__(; symbols: __init__, weight_loader, forward, _forward_trtllm, touching `__init__, weight_loader, forward`; `test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _reference, _permute, test_expert_tp_finalize_fallback_matches_unsharded, fake_all_reduce, touching `_reference, _permute, test_expert_tp_finalize_fallback_matches_unsharded`.
- Code diff details:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +82/-0 (82 lines); hunks: -26,9 +26,11; -96,6 +98,7 @@ def __init__(; symbols: __init__, _forward_marlin, forward
  - `python/sglang/srt/models/muse_spark.py` modified +61/-8 (69 lines); hunks: -480,15 +480,28 @@ def __init__(; -597,18 +610,21 @@ def __init__(; symbols: __init__, _copy_expert_stack, _shard_expert_intermediate
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +28/-0 (28 lines); hunks: -25,6 +25,7; -101,8 +102,12 @@ def __init__(; symbols: __init__, weight_loader, forward, _forward_trtllm
  - `test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _reference, _permute, test_expert_tp_finalize_fallback_matches_unsharded, fake_all_reduce
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +19/-0 (19 lines); hunks: -1184,3 +1184,22 @@ python -m sglang.launch_server \
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
@@ -26,9 +26,11 @@
+from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared
+from sglang.srt.distributed import moe_tensor_model_parallel_all_reduce
@@ -96,6 +98,7 @@ def __init__(
+        expert_tp_size: int = 1,
@@ -107,6 +110,7 @@ def __init__(
+        self.expert_tp_size = expert_tp_size
diff -- python/sglang/srt/models/muse_spark.py
@@ -480,15 +480,28 @@ def __init__(
-            if not int4_checkpoint:
-                raise ValueError(
-                    "The torch-native Muse MoE requires expert TP1; use EP equal "
-                    "to TP. Expert TP is implemented for int4 checkpoints only."
-                )
-                    "Muse int4 experts support either expert TP or EP, not both"
diff -- python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py
@@ -25,6 +25,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +82/-0; `python/sglang/srt/models/muse_spark.py` modified +61/-8; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +28/-0
  - tests: `test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py` added +86/-0
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +19/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52550 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 1f8cf90a

- Link: https://github.com/sgl-project/sglang/pull/52550
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `e6366d62087d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +2606/-1659, 6502 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +420/-1004 (1424 lines); hunks: -1,31 +1,36; -161,10 +166,10 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +420/-1004 (1424 lines); hunks: -1,31 +1,36; -161,10 +166,10 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,31 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@df623226b122 plus open PRs #4853, #5063, #5065, #5137), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@1f8cf90a7ba3 plus open PRs #4853, #5065, #5137, #5143, #5186), with SA-specific settings removed.
- "generatedOn": "2026-11-18",
+ "generatedOn": "2026-11-23",
-  "main": "df623226b1225bbb8070ac167ec969b07a65a000",
+  "main": "1f8cf90a7ba3b44e5586d542e8820187914b7bae",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +420/-1004
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53052 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main ad39ddd2

- Link: https://github.com/sgl-project/sglang/pull/53052
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `b323e8e6e3aa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +2206/-3041, 982 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +26/-16 (42 lines); hunks: -1,36 +1,46; -707,7 +717,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +26/-16 (42 lines); hunks: -1,36 +1,46; -707,7 +717,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,36 +1,46 @@
-// (SemiAnalysisAI/InferenceX main@1f8cf90a7ba3 plus open PRs #4853, #5065, #5137, #5143, #5186), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ad39ddd246b7 plus open PRs #5065, #5137, #5143, #5186, #5194, #5235, #5236), with SA-specific settings removed.
- "generatedOn": "2026-11-23",
+ "generatedOn": "2026-11-24",
-  "main": "1f8cf90a7ba3b44e5586d542e8820187914b7bae",
+  "main": "ad39ddd246b7feb092e05a0236545609cff37915",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +26/-16
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #51760 - [Doc] [AMD] cookbook: Muse Spark Open MI355X HiCache frees out-of-window SWA slots

- Link: https://github.com/sgl-project/sglang/pull/51760
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `a8fa697343fd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-0, 17 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-0 (3 lines); hunks: -454,6 +454,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](h...; -498,6 +499,8 @@ python -m sglang.launch_server \.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-0 (3 lines); hunks: -454,6 +454,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](h...; -498,6 +499,8 @@ python -m sglang.launch_server \
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -454,6 +454,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](https://inferencex.se
+- **SWA slot reuse.** The HiCache flags set `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`, which frees SWA KV slots that have left the sliding window, so the SWA pool no l
@@ -498,6 +499,8 @@ python -m sglang.launch_server \
+SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1 \
+HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 \
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53390 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 90afb027

- Link: https://github.com/sgl-project/sglang/pull/53390
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `e49df2e59890`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +2577/-3802, 6142 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-16 (37 lines); hunks: -1,47 +1,52.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-16 (37 lines); hunks: -1,47 +1,52
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,47 +1,52 @@
-// (SemiAnalysisAI/InferenceX main@ad39ddd246b7 plus open PRs #5065, #5137, #5143, #5186, #5194, #5235, #5236), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@90afb0275685 plus open PRs #5021, #5065, #5143, #5194, #5233, #5236, #5242, #5246), with SA-specific settings removed.
- "generatedOn": "2026-11-24",
+ "generatedOn": "2026-11-26",
-  "main": "ad39ddd246b7feb092e05a0236545609cff37915",
+  "main": "90afb0275685b413980787a49ef31e1a6ca497e6",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-16
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #51524 - [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does

- Link: https://github.com/sgl-project/sglang/pull/51524
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py`; associated commits `db8c562023fd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 126 files, +268/-128, 1615 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +2/-1 (3 lines); hunks: -5,9 +5,10.
- Code diff details:
  - `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +2/-1 (3 lines); hunks: -5,9 +5,10
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py
@@ -5,9 +5,10 @@
-from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
+register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52743 - [Feat] [AMD] kernels: Add a TLX kernel backend and move the TLX kernels into their operator groups

- Link: https://github.com/sgl-project/sglang/pull/52743
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/rocm_muse_spark/model.py`; associated commits `38eae8b0574e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +153/-825, 1206 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/rocm_muse_spark/model.py` modified +1/-1 (2 lines); hunks: -231,7 +231,7 @@ def _run_tlx_moe(; symbols: _run_tlx_moe, touching `_run_tlx_moe`.
- Code diff details:
  - `python/sglang/srt/rocm_muse_spark/model.py` modified +1/-1 (2 lines); hunks: -231,7 +231,7 @@ def _run_tlx_moe(; symbols: _run_tlx_moe
- Key code excerpts:

```diff
diff -- python/sglang/srt/rocm_muse_spark/model.py
@@ -231,7 +231,7 @@ def _run_tlx_moe(
-        from sglang.kernels.tlx_ops.kernels.moe.gfx950 import moe
+        from sglang.kernels.ops.moe.tlx_moe import moe
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/rocm_muse_spark/model.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/rocm_muse_spark/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #45520 - [Fix] [NVIDIA] modelopt-nvfp4: Resolve the MoE runner once per layer, on the worker's GPU

- Link: https://github.com/sgl-project/sglang/pull/45520
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`; associated commits `2814704596e0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +1490/-115, 2126 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-25 (33 lines); hunks: -31,13 +31,13; -55,15 +55,6; symbols: _resolve_moe_runner_backend, _DirectDispatcher, __init__, touching `_resolve_moe_runner_backend, _DirectDispatcher, __init__`.
- Code diff details:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-25 (33 lines); hunks: -31,13 +31,13; -55,15 +55,6; symbols: _resolve_moe_runner_backend, _DirectDispatcher, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
@@ -31,13 +31,13 @@
-from sglang.srt.layers.moe import MoeRunnerBackend, get_moe_runner_backend
-from sglang.srt.utils.device import get_device_capability, is_cuda
+from sglang.srt.layers.quantization.modelopt_quant import _worker_device_capability
+from sglang.srt.utils.device import is_cuda
@@ -55,15 +55,6 @@
-def _resolve_moe_runner_backend():
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-25
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53890 - [Fix] muse-spark: Isolate vision encoding from language sequence parallelism

- Link: https://github.com/sgl-project/sglang/pull/53890
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_spark_omni.py`; associated commits `d9e84d9769f0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-4, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark_omni.py` modified +6/-4 (10 lines); hunks: -36,7 +36,7; -285,9 +285,11 @@ def _encode_vision(self, inputs: list[torch.Tensor]) -> tor...; symbols: _encode_vision, touching `_encode_vision`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark_omni.py` modified +6/-4 (10 lines); hunks: -36,7 +36,7; -285,9 +285,11 @@ def _encode_vision(self, inputs: list[torch.Tensor]) -> tor...; symbols: _encode_vision
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark_omni.py
@@ -36,7 +36,7 @@
-from sglang.srt.runtime_context import get_disagg, get_mm, get_parallel
+from sglang.srt.runtime_context import get_disagg, get_forward, get_mm, get_parallel
@@ -285,9 +285,11 @@ def _encode_vision(self, inputs: list[torch.Tensor]) -> torch.Tensor:
-        output, _ = self.model.vision_projection(
-            self.model.vision_adapter(self.model.vision_tower(inputs))
-        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark_omni.py` modified +6/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark_omni.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53988 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main a76d56f2

- Link: https://github.com/sgl-project/sglang/pull/53988
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `7258c2c8c0da`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1632/-580, 3273 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +235/-65 (300 lines); hunks: -1,46 +1,31; -694,12 +679,187 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +235/-65 (300 lines); hunks: -1,46 +1,31; -694,12 +679,187 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,46 +1,31 @@
-// (SemiAnalysisAI/InferenceX main@90afb0275685 plus open PRs #5021, #5065, #5143, #5194, #5233, #5236, #5242, #5246), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@a76d56f23f75 plus open PRs #5021, #5063, #5065, #5194, #5242), with SA-specific settings removed.
- "generatedOn": "2026-11-26",
+ "generatedOn": "2026-11-29",
-  "main": "90afb0275685b413980787a49ef31e1a6ca497e6",
+  "main": "a76d56f23f75c1545376c47c53407f99fe0f1f3a",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +235/-65
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #54054 - [Doc] cookbook: Render AgentX sidecar-mode launches with their pinned srt-slurm

- Link: https://github.com/sgl-project/sglang/pull/54054
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `135daf6d5a25`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +249/-349, 1166 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +12/-15 (27 lines); hunks: -1,6 +1,6; -9,28 +9,23 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +12/-15 (27 lines); hunks: -1,6 +1,6; -9,28 +9,23 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,6 +1,6 @@
-// (SemiAnalysisAI/InferenceX main@a76d56f23f75 plus open PRs #5021, #5063, #5065, #5194, #5242), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@a76d56f23f75 plus open PRs #5021, #5063, #5065, #5242), with SA-specific settings removed.
@@ -9,28 +9,23 @@ export const agentx = {
-    "run": null,
+    "run": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45930462471",
-    "status": "in-progress"
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +12/-15
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53186 - [Perf] [NVIDIA] mem_cache: Support the HND KV layout in the MHA KV writers and HiCache

- Link: https://github.com/sgl-project/sglang/pull/53186
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py`, `python/sglang/srt/models/muse_spark.py`; associated commits `e2eb414ab83a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +455/-36, 772 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` modified +3/-0 (3 lines); hunks: -398,6 +398,9 @@ def _fused_kv_store(; symbols: _fused_kv_store, touching `_fused_kv_store`; `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py` modified +39/-17 (56 lines); hunks: -34,8 +34,8 @@ def _qk_rms_norm_fwd_kernel(; -49,6 +49,7 @@ def _qk_rms_norm_fwd_kernel(; symbols: _qk_rms_norm_fwd_kernel, _store_kv, cast, touching `_qk_rms_norm_fwd_kernel, _store_kv, cast`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` modified +3/-0 (3 lines); hunks: -398,6 +398,9 @@ def _fused_kv_store(; symbols: _fused_kv_store
  - `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py` modified +39/-17 (56 lines); hunks: -34,8 +34,8 @@ def _qk_rms_norm_fwd_kernel(; -49,6 +49,7 @@ def _qk_rms_norm_fwd_kernel(; symbols: _qk_rms_norm_fwd_kernel, _store_kv, cast
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -398,6 +398,9 @@ def _fused_kv_store(
+        if k_cache.dim() == 4:
+            # HND pages [pages, heads, page, D]; the store addresses them as-is.
+            return k_cache, v_cache, cache_loc
diff -- python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py
@@ -34,8 +34,8 @@ def _qk_rms_norm_fwd_kernel(
-    K_CACHE,  # [N, NUM_KV_HEADS * D] BF16/FP8 pool; written when HAS_KV_STORE
-    V_CACHE,  # [N, NUM_KV_HEADS * D]
+    K_CACHE,  # [N, NUM_KV_HEADS * D] BF16/FP8 pool, or HND pages; written when HAS_KV_STORE
+    V_CACHE,  # same layout as K_CACHE
@@ -49,6 +49,7 @@ def _qk_rms_norm_fwd_kernel(
+    PAGE: tl.constexpr = 1,  # HND page size; 1 = slot rows
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +3/-0; `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py` modified +39/-17
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_spark.py`, `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #50244 - [Perf] DFLASH: Verify top-k sampled batches on the all-gathered top-k support (opt-in)

- Link: https://github.com/sgl-project/sglang/pull/50244
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_muse_spark_unified_memory.py`; associated commits `6a7eb7f2b66b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +1163/-18, 1366 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +30/-4 (34 lines); hunks: -7,6 +7,8; -17,7 +19,8; symbols: TestMuseSparkUnifiedMemory, setUpClass, test_gsm8k, TestMuseSparkUnifiedMemorySparseVerify, touching `TestMuseSparkUnifiedMemory, setUpClass, test_gsm8k`; `python/sglang/kernels/ops/speculative/dflash_sparse_verify.py` added +339/-0 (339 lines); hunks: -0,0 +1,339; symbols: shard_topk_width, _pack_shard_topk_kernel, _merge_support_kernel, _support_probs, touching `shard_topk_width, _pack_shard_topk_kernel, _merge_support_kernel`; `python/sglang/srt/speculative/dflash_sparse_verify.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: DFlashSparseVerify, __init__, create, eligible, touching `DFlashSparseVerify, __init__, create`; `python/sglang/srt/speculative/dflash_worker_v2.py` modified +80/-10 (90 lines); hunks: -86,6 +86,10; -799,6 +803,14 @@ def __init__(; symbols: __init__, dump_info_records, clear_info_records, sparse_verify_ct, touching `__init__, dump_info_records, clear_info_records`.
- Code diff details:
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +30/-4 (34 lines); hunks: -7,6 +7,8; -17,7 +19,8; symbols: TestMuseSparkUnifiedMemory, setUpClass, test_gsm8k, TestMuseSparkUnifiedMemorySparseVerify
  - `python/sglang/kernels/ops/speculative/dflash_sparse_verify.py` added +339/-0 (339 lines); hunks: -0,0 +1,339; symbols: shard_topk_width, _pack_shard_topk_kernel, _merge_support_kernel, _support_probs
  - `python/sglang/srt/speculative/dflash_sparse_verify.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: DFlashSparseVerify, __init__, create, eligible
  - `python/sglang/srt/speculative/dflash_worker_v2.py` modified +80/-10 (90 lines); hunks: -86,6 +86,10; -799,6 +803,14 @@ def __init__(; symbols: __init__, dump_info_records, clear_info_records, sparse_verify_ct
  - `python/sglang/srt/managers/scheduler_components/internal_state.py` modified +11/-0 (11 lines); hunks: -132,6 +132,17 @@ def _add_speculative(self, state: Dict[str, Any]) -> None:; symbols: _add_speculative, _add_dflash_sparse_verify, _add_step_times
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_muse_spark_unified_memory.py
@@ -7,6 +7,8 @@
+import requests
@@ -17,7 +19,8 @@
-register_cuda_ci(est_time=800, stage="nightly", runner_config="8-gpu-b300")
+# Two server launches: the base config and the sparse-verify subclass.
+register_cuda_ci(est_time=1600, stage="nightly", runner_config="8-gpu-b300")
@@ -26,6 +29,9 @@
diff -- python/sglang/kernels/ops/speculative/dflash_sparse_verify.py
@@ -0,0 +1,339 @@
+"""DFLASH sampled verify on each row's top-k support, from the target's vocab shards.
+With a top-k, only the top-k tokens of a verify row carry target mass. The dense
+selector verify still all-gathers the fp32 logits of every row, softcaps them, runs
+a radix top-k, scatters p and the selector's q into dense vocab-sized tensors and
+scans the vocabulary in the chain sampler. Here instead:
+1. ``pack_shard_topk``: each TP rank packs the top-``W`` (``W >= max top_k``) of
diff -- python/sglang/srt/speculative/dflash_sparse_verify.py
@@ -0,0 +1,214 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +30/-4
  - runtime: `python/sglang/kernels/ops/speculative/dflash_sparse_verify.py` added +339/-0; `python/sglang/srt/speculative/dflash_sparse_verify.py` added +214/-0; `python/sglang/srt/speculative/dflash_worker_v2.py` modified +80/-10; `python/sglang/srt/managers/scheduler_components/internal_state.py` modified +11/-0; `python/sglang/kernels/ops/sampling/topk.py` modified +6/-4; `python/sglang/srt/environ.py` modified +6/-0
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_muse_spark_unified_memory.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50828 - [Refactor] jit: Share quant helpers, drop dead code, specialize JIT modules and move host checks to TensorMatcher

- Link: https://github.com/sgl-project/sglang/pull/50828
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`, `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py`, `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`; associated commits `063b1e168835`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 58 files, +1458/-2703, 5899 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +145/-183 (328 lines); hunks: -1,5 +1,5; -43,18 +43,17 @@ struct NormGateParams {; `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py` modified +38/-32 (70 lines); hunks: -18,8 +18,27; -28,24 +47,11 @@ def _jit_module(dtype: torch.dtype, head_dim: int) -> Module:; symbols: _jit_module, precompile_rms_norm_gate, _grouped_gate_view, touching `_jit_module, precompile_rms_norm_gate, _grouped_gate_view`; `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +27/-0 (27 lines); hunks: -27,12 +27,39 @@ def _bf16_module(module):; symbols: _bf16_module, _prebuild_norm_gate, test_rms_norm_gate_matches_native, touching `_bf16_module, _prebuild_norm_gate, test_rms_norm_gate_matches_native`.
- Code diff details:
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +145/-183 (328 lines); hunks: -1,5 +1,5; -43,18 +43,17 @@ struct NormGateParams {
  - `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py` modified +38/-32 (70 lines); hunks: -18,8 +18,27; -28,24 +47,11 @@ def _jit_module(dtype: torch.dtype, head_dim: int) -> Module:; symbols: _jit_module, precompile_rms_norm_gate, _grouped_gate_view
  - `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +27/-0 (27 lines); hunks: -27,12 +27,39 @@ def _bf16_module(module):; symbols: _bf16_module, _prebuild_norm_gate, test_rms_norm_gate_matches_native
- Key code excerpts:

```diff
diff -- python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh
@@ -1,5 +1,5 @@
- * \brief Fused per-head RMS norm + sigmoid gate for the MuseSpark v1.2 attention output.
+ * Fused per-head RMS norm + sigmoid gate for the MuseSpark v1.2 attention output.
@@ -43,18 +43,17 @@ struct NormGateParams {
-/// \brief One kVecBytes vector per thread; a head_dim row spans kThreadsPerRow lanes.
+// One kVecBytes vector per thread; a head_dim row spans kThreadsPerRow lanes.
-  static constexpr bool kValid = kVecBytes <= static_cast<int32_t>(device::kMaxVecBytes) &&
diff -- python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py
@@ -18,8 +18,27 @@
-def _jit_module(dtype: torch.dtype, head_dim: int) -> Module:
-    args = make_cpp_args(dtype, head_dim, is_arch_support_pdl())
+def precompile_rms_norm_gate(
+    dtype: torch.dtype,
+    head_dim: int,
+    num_heads: int,
diff -- test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py
@@ -27,12 +27,39 @@ def _bf16_module(module):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +145/-183; `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py` modified +38/-32
  - tests: `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +27/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52182 - [Perf] [NVIDIA] muse-spark: Add a Hopper (H200) serving path with W4A16 MoE, fused attention and prefill SP

- Link: https://github.com/sgl-project/sglang/pull/52182
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `python/sglang/kernels/jit/csrc/muse_spark/THIRD_PARTY_NOTICES`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/extend_attention.cuh` and 34 files; associated commits `90d13ce5d801`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 40 files, +9912/-85, 10867 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_spark.py` modified +511/-24 (535 lines); hunks: -17,6 +17,8; -35,6 +37,9; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head, touching `MuseSpark1xLogitsProcessor, __init__, _compute_lm_head`; `python/sglang/srt/layers/muse_spark/muse_spark_sp_experts.py` added +414/-0 (414 lines); hunks: -0,0 +1,414; symbols: max_tokens, _symmetric, SymmetricAllocationFailed, SPExpertBuffers, touching `max_tokens, _symmetric, SymmetricAllocationFailed`; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +381/-2 (383 lines); hunks: -14,6 +14,8; -29,6 +31,10; symbols: _rows_kernel, _route_kernel, _trtllm_bf16_moe_supported, _triton_bf16_moe_supported, touching `_rows_kernel, _route_kernel, _trtllm_bf16_moe_supported`; `python/sglang/srt/layers/muse_spark/fused/glue.py` added +328/-0 (328 lines); hunks: -0,0 +1,328; symbols: _on_hopper, hopper_kernels_enabled, sliced_projection_gpu, _row_split_group, touching `_on_hopper, hopper_kernels_enabled, sliced_projection_gpu`.
- Code diff details:
  - `python/sglang/srt/models/muse_spark.py` modified +511/-24 (535 lines); hunks: -17,6 +17,8; -35,6 +37,9; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head
  - `python/sglang/srt/layers/muse_spark/muse_spark_sp_experts.py` added +414/-0 (414 lines); hunks: -0,0 +1,414; symbols: max_tokens, _symmetric, SymmetricAllocationFailed, SPExpertBuffers
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +381/-2 (383 lines); hunks: -14,6 +14,8; -29,6 +31,10; symbols: _rows_kernel, _route_kernel, _trtllm_bf16_moe_supported, _triton_bf16_moe_supported
  - `python/sglang/srt/layers/muse_spark/fused/glue.py` added +328/-0 (328 lines); hunks: -0,0 +1,328; symbols: _on_hopper, hopper_kernels_enabled, sliced_projection_gpu, _row_split_group
  - `test/registered/unit/layers/muse_spark/test_muse_spark_dynamic_guests.py` added +190/-0 (190 lines); hunks: -0,0 +1,190; symbols: _Group, __init__, TestMuseSparkDynamicGuests, _prepare
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -17,6 +17,8 @@
+import triton
+import triton.language as tl
@@ -35,6 +37,9 @@
+from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
+    fused_norm_residual,
+)
diff -- python/sglang/srt/layers/muse_spark/muse_spark_sp_experts.py
@@ -0,0 +1,414 @@
+"""SP experts: the W4A16 kernel pushes each route's output row to its token's owner (Hopper; None: NCCL)."""
+import ctypes
+import functools
+import logging
+from typing import Optional
+import torch
diff -- python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py
@@ -14,6 +14,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +511/-24; `python/sglang/srt/layers/muse_spark/muse_spark_sp_experts.py` added +414/-0; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +381/-2; `python/sglang/srt/layers/muse_spark/fused/glue.py` added +328/-0; `python/sglang/srt/layers/muse_spark/muse_spark_dynamic_guests.py` added +189/-0; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +137/-2
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_dynamic_guests.py` added +190/-0; `test/registered/unit/layers/muse_spark/test_muse_spark_fused_w4a16_runtime.py` added +160/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/layers/muse_spark/test_muse_spark_dynamic_guests.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_fused_w4a16_runtime.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55065 - [Doc] cookbook: Add GLM-5.3-Flash AgentX launches and refresh SemiAnalysis AgentX lanes

- Link: https://github.com/sgl-project/sglang/pull/55065
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `21b83e264aa2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +5754/-1156, 2875 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +122/-283 (405 lines); hunks: -1,32 +1,37; -859,9 +864,9 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +122/-283 (405 lines); hunks: -1,32 +1,37; -859,9 +864,9 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,32 +1,37 @@
-// (SemiAnalysisAI/InferenceX main@a76d56f23f75 plus open PRs #5021, #5063, #5065, #5242), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@1e6dd5bc3e58 plus open PRs #5063, #5312, #5346, #5354, #5364), with SA-specific settings removed.
- "generatedOn": "2026-11-29",
+ "generatedOn": "2026-12-03",
-  "main": "a76d56f23f75c1545376c47c53407f99fe0f1f3a",
+  "main": "1e6dd5bc3e58962e33c8f70eae342744280ca271",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +122/-283
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #54331 - [Refactor] cleanup: Remove dead code left by recent refactors, with no behavior change

- Link: https://github.com/sgl-project/sglang/pull/54331
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/muse_spark/muse_spark_layers.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/layers.py`; associated commits `918b20cc1a62`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 129 files, +31/-1605, 2940 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/muse_spark/muse_spark_layers.py` modified +0/-5 (5 lines); hunks: -149,11 +149,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection, touching `forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection`; `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +0/-2 (2 lines); hunks: -90,7 +90,6 @@ def _least_distortion_fit(; -152,7 +151,6 @@ def find_resize_target(; symbols: _least_distortion_fit, find_resize_target, touching `_least_distortion_fit, find_resize_target`; `python/sglang/srt/rocm_muse_spark/layers.py` modified +0/-5 (5 lines); hunks: -114,11 +114,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection, touching `forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection`.
- Code diff details:
  - `python/sglang/srt/layers/muse_spark/muse_spark_layers.py` modified +0/-5 (5 lines); hunks: -149,11 +149,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +0/-2 (2 lines); hunks: -90,7 +90,6 @@ def _least_distortion_fit(; -152,7 +151,6 @@ def find_resize_target(; symbols: _least_distortion_fit, find_resize_target
  - `python/sglang/srt/rocm_muse_spark/layers.py` modified +0/-5 (5 lines); hunks: -114,11 +114,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/muse_spark/muse_spark_layers.py
@@ -149,11 +149,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:
-class MuseSpark1xResidualConnection(nn.Module):
-    def forward(self, stream: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
-        return stream + branch.to(stream.dtype)
diff -- python/sglang/srt/multimodal/processors/muse_spark_omni.py
@@ -90,7 +90,6 @@ def _least_distortion_fit(
-    patch_size: int,
@@ -152,7 +151,6 @@ def find_resize_target(
-            patch_size,
diff -- python/sglang/srt/rocm_muse_spark/layers.py
@@ -114,11 +114,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:
-class MuseSpark1xResidualConnection(nn.Module):
-    def forward(self, stream: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
-        return stream + branch.to(stream.dtype)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_layers.py` modified +0/-5; `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +0/-2; `python/sglang/srt/rocm_muse_spark/layers.py` modified +0/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/muse_spark/muse_spark_layers.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/layers.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55336 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3 H200, DSV4.1 B300, Kimi-K3.1-Pro GB300)

- Link: https://github.com/sgl-project/sglang/pull/55336
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `e452d7d5da3f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +2029/-1149, 4277 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-8 (26 lines); hunks: -1,26 +1,36.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-8 (26 lines); hunks: -1,26 +1,36
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,26 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@1e6dd5bc3e58 plus open PRs #5063, #5312, #5346, #5354, #5364), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@e2bd14eadc46 plus open PRs #5063, #5312, #5346, #5364, #5366, #5371, #5380), with SA-specific settings removed.
- "generatedOn": "2026-12-03",
+ "generatedOn": "2026-12-04",
-  "main": "1e6dd5bc3e58962e33c8f70eae342744280ca271",
+  "main": "e2bd14eadc46b0fc2456680cb79b127331d06635",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-8
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53957 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/53957
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`; associated commits `22a8bda2c80b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1259 files, +1284/-1284, 11371 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7; `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestMuseSparkProjectionSupport, touching `TestMuseSparkProjectionSupport`.
- Code diff details:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestMuseSparkProjectionSupport
- Key code excerpts:

```diff
diff -- test/registered/e2e/models/test_muse_spark_12_b300_pd.py
@@ -24,7 +24,7 @@
-register_cuda_ci(est_time=800, stage="extra-b", runner_config="8-gpu-b300")
+register_cuda_ci(est_time=1525, stage="extra-b", runner_config="8-gpu-b300")
diff -- test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py
@@ -13,7 +13,7 @@
-register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")
+register_cpu_ci(est_time=12, stage="base-a", runner_config="cpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1; `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54533 - [Perf] dflash: Optimize the DFlash draft step by fusing small kernels

- Link: https://github.com/sgl-project/sglang/pull/54533
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/srt/models/muse_spark.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`; associated commits `6c1f608323c5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +317/-17, 521 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +17/-0 (17 lines); hunks: -75,6 +75,23 @@ def test_communicator_and_workspace_fallbacks(self):; symbols: test_communicator_and_workspace_fallbacks, test_all_gather_bounds_and_fallbacks, supported, touching `test_communicator_and_workspace_fallbacks, test_all_gather_bounds_and_fallbacks, supported`; `python/sglang/srt/models/muse_spark.py` modified +9/-0 (9 lines); hunks: -2173,6 +2173,15 @@ def post_load_weights(self) -> None:; symbols: post_load_weights, touching `post_load_weights`; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +14/-0 (14 lines); hunks: -88,6 +88,20 @@ def gemm_ag_supported(; symbols: gemm_ag_supported, all_gather_supported, all_gather, touching `gemm_ag_supported, all_gather_supported, all_gather`.
- Code diff details:
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +17/-0 (17 lines); hunks: -75,6 +75,23 @@ def test_communicator_and_workspace_fallbacks(self):; symbols: test_communicator_and_workspace_fallbacks, test_all_gather_bounds_and_fallbacks, supported
  - `python/sglang/srt/models/muse_spark.py` modified +9/-0 (9 lines); hunks: -2173,6 +2173,15 @@ def post_load_weights(self) -> None:; symbols: post_load_weights
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +14/-0 (14 lines); hunks: -88,6 +88,20 @@ def gemm_ag_supported(; symbols: gemm_ag_supported, all_gather_supported, all_gather
- Key code excerpts:

```diff
diff -- test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py
@@ -75,6 +75,23 @@ def test_communicator_and_workspace_fallbacks(self):
+    def test_all_gather_bounds_and_fallbacks(self):
+        def supported(m=16, n=8192):
+            return gather.all_gather_supported(self.comm, m, n)
+        for m in (1, gather.MAX_TOKENS):
+            self.assertTrue(supported(m))
+        self.assertFalse(supported(0))
diff -- python/sglang/srt/models/muse_spark.py
@@ -2173,6 +2173,15 @@ def post_load_weights(self) -> None:
+        else:
+            # Layer 0's input norm reads the FP32 stream: an FP32 weight lets F.rms_norm
+            # take its fused kernel instead of the unfused chain (as on ROCm). The Hopper
+            # path norms the BF16 embeddings and needs the BF16 weight.
+            first_norm = self.model.language_model.layers[0].input_layernorm
+            if first_norm._frozen_weight is not None:
diff -- python/sglang/kernels/ops/communication/muse_spark_all_gather.py
@@ -88,6 +88,20 @@ def gemm_ag_supported(
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +17/-0
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +9/-0; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +14/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56104 - [Doc] [AMD] cookbook: Update Muse Spark Open MI355X AgentX recipe to the 1205 image

- Status/date: merged / 2026-12-08T00:02:43Z

The MI355X Muse Spark Open AgentX recipe changes its ROCm image. Reproduce the recipe with the recorded December 5 build and its command, and keep comparisons with older images separate. This is a cookbook revision.

`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261205` · [Changed source: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`](https://github.com/sgl-project/sglang/blob/51d9f3de389d77052ddfd6640dfb0b36e3b12fe7/docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx) · [Full patch, 77 lines, 1 files, +27/−8](https://github.com/sgl-project/sglang/pull/56104/files)

### PR #56102 - [Chore] srt: Remove unread module variables and fix test patches that reach nothing

- Status/date: merged / 2026-12-08T00:19:49Z

This cleanup removes unread module flags (including in the ROCm Muse Spark implementation) and corrects tests that patched names no runtime path consumed. FCFS eviction now exercises admission followed by a later prefix touch. Re-run the affected tests for their observable behavior; their earlier successful mocks did not establish those paths were covered.

`def test_a_prefix_touched_after_admission_outlives_the_admitted_one(self):` · [Changed source: `test/registered/unit/mem_cache/test_fcfs_waiting_prefix_refresh.py`](https://github.com/sgl-project/sglang/blob/da2ffad9445918c1eb549fcd4bf1b08cbcd13607/test/registered/unit/mem_cache/test_fcfs_waiting_prefix_refresh.py) · [Full patch, 744 lines, 35 files, +23/−115](https://github.com/sgl-project/sglang/pull/56102/files)

### PR #54921 - [Perf] [AMD] muse-spark/moe: Pick faster routed-expert MoE tiles for EP4 verify and BF16 prefill on gfx950 (Hyperloom)

- Link: https://github.com/sgl-project/sglang/pull/54921
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py`; associated commits `878e6f1f4366`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +76/-27, 136 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +23/-22 (45 lines); hunks: -50,6 +50,11 @@ def _require_flydsl():; -88,32 +93,28 @@ def _pick_flydsl_config(M: int, topk: int, E: int, mxfp4: bo...; symbols: _require_flydsl, _pick_flydsl_config, touching `_require_flydsl, _pick_flydsl_config`.
- Code diff details:
  - `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +23/-22 (45 lines); hunks: -50,6 +50,11 @@ def _require_flydsl():; -88,32 +93,28 @@ def _pick_flydsl_config(M: int, topk: int, E: int, mxfp4: bo...; symbols: _require_flydsl, _pick_flydsl_config
- Key code excerpts:

```diff
diff -- python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py
@@ -50,6 +50,11 @@ def _require_flydsl():
+# Widest BF16 batch that keeps the verify tile. Above it the prefill tile stays: at 136-512 rows the verify tile is
+# 1.04-2.05x slower when routing concentrates on 0-20 experts per EP4 rank (MI355X), though faster on spread routing.
+_BF16_VERIFY_MAX_M = 128
@@ -88,32 +93,28 @@ def _pick_flydsl_config(M: int, topk: int, E: int, mxfp4: bool) -> dict:
-    if not mxfp4 and 32 < M <= 128:
-        # Verify widths at EP4 (64 local experts), six routings each: 33..64 rows -9% mean / never slower than the
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +23/-22
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56356 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 RTX PRO 6000, GLM-5.3 B300 / H200)

- Link: https://github.com/sgl-project/sglang/pull/56356
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `7f61bb6e6291`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +2258/-389, 3761 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +285/-119 (404 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +285/-119 (404 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,36 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@e2bd14eadc46 plus open PRs #5063, #5312, #5346, #5364, #5366, #5371, #5380), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@7e5bf5b5a26f plus open PRs #5063, #5312, #5346, #5371, #5417, #5418, #5419), with SA-specific settings removed.
- "generatedOn": "2026-12-04",
+ "generatedOn": "2026-12-08",
-  "main": "e2bd14eadc46b0fc2456680cb79b127331d06635",
+  "main": "7e5bf5b5a26f021510ce2c0a824852c99e141402",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +285/-119
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55538 - [Perf] multimodal: Cast pixel values to the model dtype before transport

- Link: https://github.com/sgl-project/sglang/pull/55538
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/muse_spark_omni.py`; associated commits `d78464bf61bc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +331/-11, 525 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +12/-4 (16 lines); hunks: -684,6 +684,7 @@ class MuseSpark1xOmniMultimodalProcessor(; -768,6 +769,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifact...; symbols: MuseSpark1xOmniMultimodalProcessor, prepare_artifact_batch, _preprocess_media, touching `MuseSpark1xOmniMultimodalProcessor, prepare_artifact_batch, _preprocess_media`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +12/-4 (16 lines); hunks: -684,6 +684,7 @@ class MuseSpark1xOmniMultimodalProcessor(; -768,6 +769,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifact...; symbols: MuseSpark1xOmniMultimodalProcessor, prepare_artifact_batch, _preprocess_media
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/muse_spark_omni.py
@@ -684,6 +684,7 @@ class MuseSpark1xOmniMultimodalProcessor(
+    pixel_values_in_model_dtype = True
@@ -768,6 +769,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifactInput]):
+                feature = self._cast_pixel_values(feature)
@@ -1077,12 +1079,18 @@ def _preprocess_media(self, loaded):
-                preprocess_image(value, self.preprocess_config)
-                for value in (loaded.images or [])
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +12/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/muse_spark_omni.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55133 - [Perf] [AMD] muse-spark: Use the BM32 BN64 verify tile for the BF16 MoE layers up to 320 rows

- Link: https://github.com/sgl-project/sglang/pull/55133
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py`; associated commits `5e2f86e1805f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +68/-7, 99 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +3/-3 (6 lines); hunks: -50,9 +50,9 @@ def _require_flydsl():; symbols: _require_flydsl, _pick_flydsl_config, touching `_require_flydsl, _pick_flydsl_config`.
- Code diff details:
  - `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +3/-3 (6 lines); hunks: -50,9 +50,9 @@ def _require_flydsl():; symbols: _require_flydsl, _pick_flydsl_config
- Key code excerpts:

```diff
diff -- python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py
@@ -50,9 +50,9 @@ def _require_flydsl():
-# Widest BF16 batch that keeps the verify tile. Above it the prefill tile stays: at 136-512 rows the verify tile is
-# 1.04-2.05x slower when routing concentrates on 0-20 experts per EP4 rank (MI355X), though faster on spread routing.
-_BF16_VERIFY_MAX_M = 128
+# Widest BF16 batch that keeps the verify tile: the most rows a verify step reached in an hour of AgentX TP4 c40 on
+# MI355X, where routing hit a median 42-54 of 64 experts per EP4 rank and the verify tile took 0.68-0.86x the time.
+_BF16_VERIFY_MAX_M = 320
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56672 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 H200 concurrency points, Muse Spark GB300 on main)

- Link: https://github.com/sgl-project/sglang/pull/56672
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `3d3b1897043c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +678/-130, 1294 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-32 (64 lines); hunks: -1,13 +1,18; -20,7 +25,7 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-32 (64 lines); hunks: -1,13 +1,18; -20,7 +25,7 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,13 +1,18 @@
-// (SemiAnalysisAI/InferenceX main@7e5bf5b5a26f plus open PRs #5063, #5312, #5346, #5371, #5417, #5418, #5419), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@303f14b87bbe plus open PRs #5312, #5346, #5371, #5417, #5418, #5419, #5460), with SA-specific settings removed.
- "generatedOn": "2026-12-08",
+ "generatedOn": "2026-12-09",
-  "main": "7e5bf5b5a26f021510ce2c0a824852c99e141402",
+  "main": "303f14b87bbea23e4d04e1846bc8b862f36e50c7",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-32
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #56564 - [Fix] [AMD] muse-spark: Serve Muse Spark on MI455X (gfx1250) without launch-script environment

- Link: https://github.com/sgl-project/sglang/pull/56564
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`; associated commits `1238600b4dd2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +72/-17, 156 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +53/-1 (54 lines); hunks: -1,6 +1,6; -540,6 +540,58 @@ SGLANG_USE_AITER_AG=0 \; `python/sglang/srt/layers/attention/aiter_backend.py` modified +10/-7 (17 lines); hunks: -1138,7 +1138,7 @@ def __init__(; -1147,14 +1147,12 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/environ.py` modified +3/-0 (3 lines); hunks: -2662,6 +2662,9 @@ class Envs:; symbols: Envs, touching `Envs`.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +53/-1 (54 lines); hunks: -1,6 +1,6; -540,6 +540,58 @@ SGLANG_USE_AITER_AG=0 \
  - `python/sglang/srt/layers/attention/aiter_backend.py` modified +10/-7 (17 lines); hunks: -1138,7 +1138,7 @@ def __init__(; -1147,14 +1147,12 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/environ.py` modified +3/-0 (3 lines); hunks: -2662,6 +2662,9 @@ class Envs:; symbols: Envs
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -1,6 +1,6 @@
-description: "Deploy Muse Spark Open with SGLang — launch recipes, feature compatibility, and tuning notes for GB300, B300, B200, H200, MI355X, Intel Xeon"
+description: "Deploy Muse Spark Open with SGLang — launch recipes, feature compatibility, and tuning notes for GB300, B300, B200, H200, MI355X, MI455X, Intel Xeon"
@@ -540,6 +540,58 @@ SGLANG_USE_AITER_AG=0 \
+### MI455X deployment
+DFlash V2 on MI455X (gfx1250) with the A8W4 TDM MoE, the gfx1250 extend and verify attention kernels, and sequence-parallel prefill. A node with four MI455X GPUs runs TP4·EP4 with
+- **Container image.** `lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261208`. It already sets `SGLANG_USE_AITER=1` and `HIP_FORCE_DEV_KERNARG=1`, so TP4 needs no other environment.
diff -- python/sglang/srt/layers/attention/aiter_backend.py
@@ -1138,7 +1138,7 @@ def __init__(
-            and _muse_gfx95_like()
+            and is_gfx95_supported()
@@ -1147,14 +1147,12 @@ def __init__(
-        # gfx1250: Triton port of the Gluon extend for full and sliding layers
-        # (SGLANG_ROCM_MUSE_GFX1250_EXTEND=1).
+        # gfx1250: Triton port of the Gluon extend for full and sliding layers.
diff -- python/sglang/srt/environ.py
@@ -2662,6 +2662,9 @@ class Envs:
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +53/-1
  - runtime: `python/sglang/srt/layers/attention/aiter_backend.py` modified +10/-7; `python/sglang/srt/environ.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/environ.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57025 - [CI] [AMD] agentx: Sync nightly recipes with InferenceX main

- Link: https://github.com/sgl-project/sglang/pull/57025
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`; associated commits `23288252ab85`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +31/-32, 197 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +3/-7 (10 lines); hunks: -1,10 +1,10; -21,9 +21,6; symbols: test_agentx_point, touching `test_agentx_point`.
- Code diff details:
  - `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +3/-7 (10 lines); hunks: -1,10 +1,10; -21,9 +21,6; symbols: test_agentx_point
- Key code excerpts:

```diff
diff -- test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py
@@ -1,10 +1,10 @@
-Runs the point AGENTX_POINT (``tp8-c6``, ``tp4-c28``, ...) of InferenceX's
+Runs the point AGENTX_POINT (``tp8-c1``, ``tp4-c28``, ...) of InferenceX's
-``sglang.test.agentx_common``. The row has two arms: TP8/EP8 on GPU KV (c6 and
-c10 with the AMD monokernel) and TP4/EP4 with HiCache host-DRAM offload. Both
+``sglang.test.agentx_common``. The row has two arms: TP8/EP8 on GPU KV (c1 to
+c17 with the AMD monokernel) and TP4/EP4 with HiCache host-DRAM offload. Both
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +3/-7
- Risk and verification: The selected diff files include tests in `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57304 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3-Flash GB300 megakernel, MiniMax-M3.1-Flash GB300 Dynamo, Qwen3.8 B200 Dynamo agg)

- Link: https://github.com/sgl-project/sglang/pull/57304
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; associated commits `ddaf8161086f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +2442/-1012, 5107 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +29/-20 (49 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +29/-20 (49 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/meta-models/muse-spark-open.jsx
@@ -1,16 +1,31 @@
-// (SemiAnalysisAI/InferenceX main@303f14b87bbe plus open PRs #5312, #5346, #5371, #5417, #5418, #5419, #5460), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ccea2e536c2d plus open PRs #5312, #5346, #5417, #5418, #5419, #5488, #5490, #5506, #5516), with SA-specific settings removed.
- "generatedOn": "2026-12-09",
+ "generatedOn": "2026-12-11",
-  "main": "303f14b87bbea23e4d04e1846bc8b862f36e50c7",
+  "main": "ccea2e536c2daeef06647ab8626ca0f4975c4470",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +29/-20
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
