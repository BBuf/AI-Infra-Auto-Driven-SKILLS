# SGLang Muse Spark 模型 PR 优化历史

## 语言模型启用序列并行时的视觉编码

[Muse Spark PR #53890](https://github.com/sgl-project/sglang/pull/53890) 于 2026-11-29 UTC 合并。已读完 `models/muse_spark_omni.py` 的全部 28 行 diff，涉及 1 个文件，+6/−4。

TP4 的分离式 prefill 在多模态预热时，视觉 patch 投影继承了语言前向的序列并行设置，每个 rank 只返回 384 个通道，无法与宽度 1536 的位置编码相加。送入视觉塔的图像和视频 token 行在各 rank 上都有完整副本。补丁用 `with get_forward().scoped(sp_active=False):` 包住视觉塔、适配器和投影，使普通 TP 路径收齐通道，离开作用域后恢复语言前向的并行设置。仓库已有开启 LayerNorm-SP 的 B300 多模态 PD 和 MMMU-Pro 测试；纯文本预热不会经过视觉塔。[当前视觉调用方](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/muse_spark_omni.py#L316-L332) · [集成测试](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/test/registered/e2e/models/test_muse_spark_12_b300_pd.py)

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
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

## PR 覆盖总览

- Git 时间线核对至 [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2)（2026-12-12）
- git 追溯 PR 数: 121
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 121
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #44527 - [Cookbook] Add cookbook for muse spark open

- 链接: https://github.com/sgl-project/sglang/pull/44527
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`；关联提交 `a8aaf95b58e0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1206/-20，可读 patch 1411 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-spark.jsx` added +620/-0 (620 lines); hunks: -0,0 +1,620；`docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` added +482/-0 (482 lines); hunks: -0,0 +1,482。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` added +620/-0 (620 lines); hunks: -0,0 +1,620
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` added +482/-0 (482 lines); hunks: -0,0 +1,482
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` added +620/-0; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` added +482/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44654 - [Doc] cookbook: Add SemiAnalysis AgentX launches to Muse Spark Open, refresh DeepSeek-V4.1-Flash

- 链接: https://github.com/sgl-project/sglang/pull/44654
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `fd4b75c69600`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+3411/-490，可读 patch 4777 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` added +1584/-0 (1584 lines); hunks: -0,0 +1,1584；`docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +14/-1 (15 lines); hunks: -25,7 +25,7 @@ Choose your **Hardware Platform**, **Strategy**, and **Quantiz...; -35,6 +35,19 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` added +1584/-0 (1584 lines); hunks: -0,0 +1,1584
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +14/-1 (15 lines); hunks: -25,7 +25,7 @@ Choose your **Hardware Platform**, **Strategy**, and **Quantiz...; -35,6 +35,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` added +1584/-0; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +14/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44687 - [Doc] cookbook: Add Muse Spark Open SWA ratio calculator

- 链接: https://github.com/sgl-project/sglang/pull/44687
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `dfc89580f122`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+233/-0，可读 patch 243 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +29/-0 (29 lines); hunks: -27,6 +27,35 @@ import { config } from "/src/snippets/configs/meta-models/mus...。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +29/-0 (29 lines); hunks: -27,6 +27,35 @@ import { config } from "/src/snippets/configs/meta-models/mus...
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +29/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44712 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches for Qwen3.5 and DeepSeek-V4.1-Flash GB300

- 链接: https://github.com/sgl-project/sglang/pull/44712
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `5e240a200dd0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+827/-1423，可读 patch 3401 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +127/-139 (266 lines); hunks: -1,37 +1,22; -145,8 +130,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +127/-139 (266 lines); hunks: -1,37 +1,22; -145,8 +130,10 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +127/-139
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44665 - [Feat] kernels: Add muse spark operators and collective GEMM (2/5)

- 链接: https://github.com/sgl-project/sglang/pull/44665
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` 等 6 个文件；关联提交 `456231e2517d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+13752/-17，可读 patch 13995 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` added +759/-0 (759 lines); hunks: -0,0 +1,759；`python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` added +658/-0 (658 lines); hunks: -0,0 +1,658；`python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` added +399/-0 (399 lines); hunks: -0,0 +1,399；`python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` added +318/-0 (318 lines); hunks: -0,0 +1,318。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` added +759/-0 (759 lines); hunks: -0,0 +1,759
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` added +658/-0 (658 lines); hunks: -0,0 +1,658
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` added +399/-0 (399 lines); hunks: -0,0 +1,399
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` added +318/-0 (318 lines); hunks: -0,0 +1,318
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` added +171/-0 (171 lines); hunks: -0,0 +1,171
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` added +759/-0; `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` added +658/-0; `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` added +399/-0; `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` added +318/-0; `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` added +171/-0; `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh` added +96/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44947 - Revert "[Doc] cookbook: Add Muse Spark Open SWA ratio calculator"

- 链接: https://github.com/sgl-project/sglang/pull/44947
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `a8b939da436b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+0/-233，可读 patch 243 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-29 (29 lines); hunks: -27,35 +27,6 @@ import { config } from "/src/snippets/configs/meta-models/mus...。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-29 (29 lines); hunks: -27,35 +27,6 @@ import { config } from "/src/snippets/configs/meta-models/mus...
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-29
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44666 - [Feat] srt: Add muse spark runtime, multimodal support and tests (3/5)

- 链接: https://github.com/sgl-project/sglang/pull/44666
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/muse_spark_hook.py`, `python/sglang/srt/configs/muse_spark.py`, `python/sglang/srt/layers/muse_spark/__init__.py`, `python/sglang/srt/layers/muse_spark/muse_spark_audio.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` 等 15 个文件；关联提交 `d33dd0566a1a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 82 个文件，+9175/-224，可读 patch 10625 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` added +1600/-0 (1600 lines); hunks: -0,0 +1,1600; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head, _quantization_name，涉及 `MuseSpark1xLogitsProcessor, __init__, _compute_lm_head`；`python/sglang/srt/multimodal/processors/muse_spark_omni.py` added +1252/-0 (1252 lines); hunks: -0,0 +1,1252; symbols: PreprocessConfig, token_patch_size, format_timestamp, VideoFeatures，涉及 `PreprocessConfig, token_patch_size, format_timestamp`；`python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` added +756/-0 (756 lines); hunks: -0,0 +1,756; symbols: _resolve_moe_runner_backend, _DirectDispatcher, set_quant_config, MuseSpark1xFp4Experts，涉及 `_resolve_moe_runner_backend, _DirectDispatcher, set_quant_config`；`python/sglang/srt/layers/muse_spark/muse_spark_navit.py` added +644/-0 (644 lines); hunks: -0,0 +1,644; symbols: pad_navit_for_unaligned_cpu_tp, _rope_frequencies, _patch_grid_positions, _apply_rope，涉及 `pad_navit_for_unaligned_cpu_tp, _rope_frequencies, _patch_grid_positions`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` added +1600/-0 (1600 lines); hunks: -0,0 +1,1600; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head, _quantization_name
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` added +1252/-0 (1252 lines); hunks: -0,0 +1,1252; symbols: PreprocessConfig, token_patch_size, format_timestamp, VideoFeatures
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` added +756/-0 (756 lines); hunks: -0,0 +1,756; symbols: _resolve_moe_runner_backend, _DirectDispatcher, set_quant_config, MuseSpark1xFp4Experts
  - `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` added +644/-0 (644 lines); hunks: -0,0 +1,644; symbols: pad_navit_for_unaligned_cpu_tp, _rope_frequencies, _patch_grid_positions, _apply_rope
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` added +609/-0 (609 lines); hunks: -0,0 +1,609; symbols: _trtllm_bf16_moe_supported, _triton_bf16_moe_supported, MuseSpark1xBf16Experts, __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` added +1600/-0; `python/sglang/srt/multimodal/processors/muse_spark_omni.py` added +1252/-0; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` added +756/-0; `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` added +644/-0; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` added +609/-0; `python/sglang/srt/models/muse_spark_omni.py` added +476/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45111 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with twelve open InferenceX PRs

- 链接: https://github.com/sgl-project/sglang/pull/45111
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `af9bb2a32d4a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+5095/-1658，可读 patch 6185 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1076/-179 (1255 lines); hunks: -1,21 +1,71; -36,6 +86,14 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1076/-179 (1255 lines); hunks: -1,21 +1,71; -36,6 +86,14 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1076/-179
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44975 - [CI] tests: Re-enable muse spark B300 PD coverage

- 链接: https://github.com/sgl-project/sglang/pull/44975
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`；关联提交 `642a671c300b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-6，可读 patch 14 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-6 (7 lines); hunks: -24,12 +24,7。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-6 (7 lines); hunks: -24,12 +24,7
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45112 - [Refactor] kernels: Regroup operators by computation and dissolve ops/muse_spark

- 链接: https://github.com/sgl-project/sglang/pull/45112
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh`, `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py`, `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store_helion.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` 等 28 个文件；关联提交 `693d33330647`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 430 个文件，+9232/-8443，可读 patch 22890 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: FinalizePushWorkspace, __init__, uses_one_shot_push, can_fuse，涉及 `FinalizePushWorkspace, __init__, uses_one_shot_push`；`python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` renamed +3/-73 (76 lines); hunks: -14,72 +14,16; -101,20 +45,6 @@ def reserve_projection_workspace(comm: Optional[CustomAllRed...; symbols: _jit_module, gemm_ag_supported, reserve_projection_workspace, all_gather，涉及 `_jit_module, gemm_ag_supported, reserve_projection_workspace`；`python/sglang/srt/models/muse_spark.py` modified +43/-21 (64 lines); hunks: -19,25 +19,23; -48,6 +46,11; symbols: _use_split_bf16_router, _fused_norm_boundary, MuseSpark1xRouter, __init__，涉及 `_use_split_bf16_router, _fused_norm_boundary, MuseSpark1xRouter`；`python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-6 (14 lines); hunks: -19,13 +19,15; -35,7 +37,7。
- 代码 diff 细节:
  - `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: FinalizePushWorkspace, __init__, uses_one_shot_push, can_fuse
  - `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` renamed +3/-73 (76 lines); hunks: -14,72 +14,16; -101,20 +45,6 @@ def reserve_projection_workspace(comm: Optional[CustomAllRed...; symbols: _jit_module, gemm_ag_supported, reserve_projection_workspace, all_gather
  - `python/sglang/srt/models/muse_spark.py` modified +43/-21 (64 lines); hunks: -19,25 +19,23; -48,6 +46,11; symbols: _use_split_bf16_router, _fused_norm_boundary, MuseSpark1xRouter, __init__
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-6 (14 lines); hunks: -19,13 +19,15; -35,7 +37,7
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +5/-5 (10 lines); hunks: -16,12 +16,12; -31,7 +31,7
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` added +139/-0; `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` renamed +3/-73; `python/sglang/srt/models/muse_spark.py` modified +43/-21; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-6; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +5/-5; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` renamed +3/-135
  - tests: `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` added +118/-0; `test/registered/kernels/ops/moe/test_muse_spark_routing.py` added +112/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45311 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with five open InferenceX PRs

- 链接: https://github.com/sgl-project/sglang/pull/45311
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `9e231077722f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1803/-2061，可读 patch 5452 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +76/-298 (374 lines); hunks: -1,72 +1,37; -90,10 +55,6 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +76/-298 (374 lines); hunks: -1,72 +1,37; -90,10 +55,6 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +76/-298
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45356 - [Fix] muse_spark: support unified KV memory with TRT-LLM

- 链接: https://github.com/sgl-project/sglang/pull/45356
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_spark.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`；关联提交 `cfec1b91bb33`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+123/-5，可读 patch 165 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_muse_spark_unified_memory.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: TestMuseSparkUnifiedMemory, setUpClass, tearDownClass, test_gsm8k，涉及 `TestMuseSparkUnifiedMemory, setUpClass, tearDownClass`；`python/sglang/srt/models/muse_spark.py` modified +5/-1 (6 lines); hunks: -91,7 +91,7; -353,6 +353,10 @@ def __init__(self, config: MuseSparkTextConfig, layer_idx:...; symbols: __init__, _fused_kv_store，涉及 `__init__, _fused_kv_store`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: TestMuseSparkUnifiedMemory, setUpClass, tearDownClass, test_gsm8k
  - `python/sglang/srt/models/muse_spark.py` modified +5/-1 (6 lines); hunks: -91,7 +91,7; -353,6 +353,10 @@ def __init__(self, config: MuseSparkTextConfig, layer_idx:...; symbols: __init__, _fused_kv_store
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_muse_spark_unified_memory.py` added +110/-0
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +5/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_muse_spark_unified_memory.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45428 - [CI] muse_spark: Use complete local checkpoints in model tests

- 链接: https://github.com/sgl-project/sglang/pull/45428
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/test/muse_spark_utils.py`, `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`；关联提交 `583cfc4d55dd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+66/-10，可读 patch 137 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +5/-5 (10 lines); hunks: -11,14 +11,14; -53,12 +53,12 @@ class TestMuseSpark12B300PD(SpecDecodingMixin, PDDisaggregat...; symbols: TestMuseSpark12B300PD, setUpClass，涉及 `TestMuseSpark12B300PD, setUpClass`；`test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-5 (10 lines); hunks: -8,12 +8,12; -29,12 +29,12 @@ class TestMuseSparkUnifiedMemory(DefaultServerBase):; symbols: TestMuseSparkUnifiedMemory, setUpClass，涉及 `TestMuseSparkUnifiedMemory, setUpClass`；`python/sglang/test/muse_spark_utils.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: try_cached_muse_spark_model，涉及 `try_cached_muse_spark_model`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +5/-5 (10 lines); hunks: -11,14 +11,14; -53,12 +53,12 @@ class TestMuseSpark12B300PD(SpecDecodingMixin, PDDisaggregat...; symbols: TestMuseSpark12B300PD, setUpClass
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-5 (10 lines); hunks: -8,12 +8,12; -29,12 +29,12 @@ class TestMuseSparkUnifiedMemory(DefaultServerBase):; symbols: TestMuseSparkUnifiedMemory, setUpClass
  - `python/sglang/test/muse_spark_utils.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: try_cached_muse_spark_model
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +5/-5; `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-5; `python/sglang/test/muse_spark_utils.py` added +56/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`, `python/sglang/test/muse_spark_utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45454 - [CI] muse_spark: Move unified memory test to B300

- 链接: https://github.com/sgl-project/sglang/pull/45454
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_muse_spark_unified_memory.py`；关联提交 `b008ec3de6a6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+3/-3，可读 patch 27 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_muse_spark_unified_memory.py
@@ -17,7 +17,7 @@
-register_cuda_ci(est_time=800, stage="extra-b", runner_config="4-gpu-b200")
+register_cuda_ci(est_time=800, stage="extra-b", runner_config="8-gpu-b300")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_muse_spark_unified_memory.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- 链接: https://github.com/sgl-project/sglang/pull/44993
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`；关联提交 `4f8f06faf3ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+2599/-372，可读 patch 4583 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +2/-1 (3 lines); hunks: -108,11 +108,13 @@ def __init__(; -127,7 +129,6 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-0 (2 lines); hunks: -22,6 +22,7; -110,6 +111,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +2/-1 (3 lines); hunks: -108,11 +108,13 @@ def __init__(; -127,7 +129,6 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-0 (2 lines); hunks: -22,6 +22,7; -110,6 +111,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +2/-1; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44994 - [Refactor] moe: Derive routing inputs from the layer and active forward

- 链接: https://github.com/sgl-project/sglang/pull/44994
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`；关联提交 `299a75ac5d96`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 83 个文件，+3913/-639，可读 patch 6572 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-4 (12 lines); hunks: -387,6 +387,9 @@ def _marlin_expert_outputs(; -398,7 +401,7 @@ def _marlin_expert_outputs(; symbols: _marlin_expert_outputs, _forward_marlin，涉及 `_marlin_expert_outputs, _forward_marlin`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-4 (12 lines); hunks: -387,6 +387,9 @@ def _marlin_expert_outputs(; -398,7 +401,7 @@ def _marlin_expert_outputs(; symbols: _marlin_expert_outputs, _forward_marlin
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45513 - [Doc] cookbook: Add GLM-5.3 AgentX section and refresh with eight open InferenceX PRs

- 链接: https://github.com/sgl-project/sglang/pull/45513
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `1689cb2d5262`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2698/-1040，可读 patch 1739 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1887/-709 (2596 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1887/-709 (2596 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1887/-709
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45629 - [Doc] cookbook: Add Muse Spark Open GB300 Dynamo + SGLang deployments measured with AA AgentPerf

- 链接: https://github.com/sgl-project/sglang/pull/45629
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `5f62e23d3051`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+395/-0，可读 patch 402 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +395/-0 (395 lines); hunks: -48,6 +48,401 @@ import { agentx } from "/src/snippets/agentx/meta-models/mus...。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +395/-0 (395 lines); hunks: -48,6 +48,401 @@ import { agentx } from "/src/snippets/agentx/meta-models/mus...
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +395/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45631 - [Perf] logits: Write lm_head logits straight into the fp32 logits buffer

- 链接: https://github.com/sgl-project/sglang/pull/45631
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_spark.py`；关联提交 `f1e26dc658be`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+155/-28，可读 patch 269 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` modified +12/-2 (14 lines); hunks: -111,9 +111,13 @@ def __init__(self, config, **kwargs):; -126,10 +130,16 @@ def _compute_lm_head(self, hidden_states, lm_head, embeddi...; symbols: __init__, _compute_lm_head，涉及 `__init__, _compute_lm_head`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` modified +12/-2 (14 lines); hunks: -111,9 +111,13 @@ def __init__(self, config, **kwargs):; -126,10 +130,16 @@ def _compute_lm_head(self, hidden_states, lm_head, embeddi...; symbols: __init__, _compute_lm_head
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +12/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45689 - [Doc] [AMD] cookbook: Add Muse Spark Open MI355X AgentX recipe

- 链接: https://github.com/sgl-project/sglang/pull/45689
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `f91b81b82ac7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+44/-0，可读 patch 51 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +44/-0 (44 lines); hunks: -443,6 +443,50 @@ python3 -m dynamo.sglang \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +44/-0 (44 lines); hunks: -443,6 +443,50 @@ python3 -m dynamo.sglang \
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +44/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45749 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with five open InferenceX PRs

- 链接: https://github.com/sgl-project/sglang/pull/45749
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `12370da1157d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1646/-1122，可读 patch 5616 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +61/-63 (124 lines); hunks: -1,52 +1,37; -173,18 +158,20 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +61/-63 (124 lines); hunks: -1,52 +1,37; -173,18 +158,20 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +61/-63
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45422 - [Fix] [KDA] cookbook: add MoE runner backend to Muse Spark BF16 recipes

- 链接: https://github.com/sgl-project/sglang/pull/45422
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-spark.jsx`；关联提交 `e43f6128a0d0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-0，可读 patch 24 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-0 (3 lines); hunks: -343,6 +343,7 @@ export const config = {; -395,6 +396,7 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-0 (3 lines); hunks: -343,6 +343,7 @@ export const config = {; -395,6 +396,7 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -343,6 +343,7 @@ export const config = {
+        "--moe-runner-backend flashinfer_trtllm",
@@ -395,6 +396,7 @@ export const config = {
+        "--moe-runner-backend flashinfer_trtllm",
@@ -446,6 +448,7 @@ export const config = {
+        "--moe-runner-backend flashinfer_trtllm",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-spark.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45429 - [Perf] [KDA] cookbook: enable custom all-reduce for GB300 BF16 Muse Spark

- 链接: https://github.com/sgl-project/sglang/pull/45429
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-spark.jsx`；关联提交 `0ec3fee429b6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-1，可读 patch 11 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-1 (4 lines); hunks: -389,7 +389,9 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-1 (4 lines); hunks: -389,7 +389,9 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-spark.jsx
@@ -389,7 +389,9 @@ export const config = {
-      env: [],
+      // Expandable segments admit the two-node NVL72 TP8 group to custom
+      // all-reduce v2; without them decode all-reduce falls back to NCCL.
+      env: ["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"],
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +3/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-spark.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45508 - [Perf] [KDA] muse_spark: Run the one-token router GEMV on CuTe DSL

- 链接: https://github.com/sgl-project/sglang/pull/45508
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py`, `python/sglang/srt/models/muse_spark.py`, `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`；关联提交 `851419717a14`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+351/-0，可读 patch 378 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` modified +7/-0 (7 lines); hunks: -30,6 +30,10; -231,6 +235,9 @@ def forward_split2(self, hidden_states: torch.Tensor) -> tor...; symbols: forward_split2, forward，涉及 `forward_split2, forward`；`python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` added +203/-0 (203 lines); hunks: -0,0 +1,203; symbols: _experts_per_cta, _is_sm100_family, router_gemv_cute_eligible, router_gemv_cute，涉及 `_experts_per_cta, _is_sm100_family, router_gemv_cute_eligible`；`test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: _router, _inputs, _check, test_router_logits_semantics，涉及 `_router, _inputs, _check`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` modified +7/-0 (7 lines); hunks: -30,6 +30,10; -231,6 +235,9 @@ def forward_split2(self, hidden_states: torch.Tensor) -> tor...; symbols: forward_split2, forward
  - `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` added +203/-0 (203 lines); hunks: -0,0 +1,203; symbols: _experts_per_cta, _is_sm100_family, router_gemv_cute_eligible, router_gemv_cute
  - `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: _router, _inputs, _check, test_router_logits_semantics
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +7/-0; `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` added +203/-0
  - tests: `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` added +132/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45637 - [Perf] [KDA] muse_spark: use BLOCK_M 240 for BF16 MegaMoE prefill shards

- 链接: https://github.com/sgl-project/sglang/pull/45637
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py`；关联提交 `635836129b80`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+56/-1，可读 patch 84 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py` modified +56/-1 (57 lines); hunks: -8,14 +8,24; -306,6 +316,49 @@ def _get_symm_buffer(layer, group, capacity, device):; symbols: _dimensions, _get_symm_buffer, _heuristic_block_m, _tile_override，涉及 `_dimensions, _get_symm_buffer, _heuristic_block_m`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py` modified +56/-1 (57 lines); hunks: -8,14 +8,24; -306,6 +316,49 @@ def _get_symm_buffer(layer, group, capacity, device):; symbols: _dimensions, _get_symm_buffer, _heuristic_block_m, _tile_override
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py` modified +56/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45845 - [Fix] CI: add missing entry point to Muse Spark router test

- 链接: https://github.com/sgl-project/sglang/pull/45845
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`；关联提交 `913e91ed51fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+6/-0，可读 patch 17 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +6/-0 (6 lines); hunks: -9,6 +9,8; -130,3 +132,7 @@ def test_router_tf32_precision_keeps_multi_row_on_cublas():; symbols: test_router_tf32_precision_keeps_multi_row_on_cublas，涉及 `test_router_tf32_precision_keeps_multi_row_on_cublas`。
- 代码 diff 细节:
  - `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +6/-0 (6 lines); hunks: -9,6 +9,8; -130,3 +132,7 @@ def test_router_tf32_precision_keeps_multi_row_on_cublas():; symbols: test_router_tf32_precision_keeps_multi_row_on_cublas
- 关键代码摘录:

```diff
diff -- test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py
@@ -9,6 +9,8 @@
+import sys
@@ -130,3 +132,7 @@ def test_router_tf32_precision_keeps_multi_row_on_cublas():
+if __name__ == "__main__":
+    sys.exit(pytest.main([__file__, "-v"]))
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +6/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45700 - [Feat] HiCache: Support fused DFLASH KV in unified hybrid SWA pools

- 链接: https://github.com/sgl-project/sglang/pull/45700
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_muse_spark_unified_memory.py`；关联提交 `698651acd065`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+163/-28，可读 patch 324 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-2 (7 lines); hunks: -1,4 +1,4; -63,6 +63,9 @@ def setUpClass(cls):; symbols: setUpClass, tearDownClass, test_gsm8k，涉及 `setUpClass, tearDownClass, test_gsm8k`；`python/sglang/srt/mem_cache/kv_cache_configurator.py` modified +47/-26 (73 lines); hunks: -819,9 +819,9 @@ def _fused_draft_from_target_buffer(self, alloc):; -832,9 +832,8 @@ def _fused_draft_from_target_buffer(self, alloc):; symbols: _fused_draft_from_target_buffer, _fused_draft_decision，涉及 `_fused_draft_from_target_buffer, _fused_draft_decision`；`python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +56/-0 (56 lines); hunks: -44,6 +44,7; -1755,6 +1756,61 @@ def build_swa_draft_pools(; symbols: build_swa_draft_pools, validate_fused_hicache_draft, build_hicache_draft_sidecars，涉及 `build_swa_draft_pools, validate_fused_hicache_draft, build_hicache_draft_sidecars`；`python/sglang/srt/speculative/base_spec_worker.py` modified +29/-0 (29 lines); hunks: -24,6 +24,7; -279,6 +280,24 @@ def _build_hicache_draft_plan(self) -> HiCacheDraftPlan:; symbols: HiCacheDraftMode, _build_hicache_draft_plan, init_hicache_draft_plan, _wait_for_fused_hicache_load，涉及 `HiCacheDraftMode, _build_hicache_draft_plan, init_hicache_draft_plan`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-2 (7 lines); hunks: -1,4 +1,4; -63,6 +63,9 @@ def setUpClass(cls):; symbols: setUpClass, tearDownClass, test_gsm8k
  - `python/sglang/srt/mem_cache/kv_cache_configurator.py` modified +47/-26 (73 lines); hunks: -819,9 +819,9 @@ def _fused_draft_from_target_buffer(self, alloc):; -832,9 +832,8 @@ def _fused_draft_from_target_buffer(self, alloc):; symbols: _fused_draft_from_target_buffer, _fused_draft_decision
  - `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +56/-0 (56 lines); hunks: -44,6 +44,7; -1755,6 +1756,61 @@ def build_swa_draft_pools(; symbols: build_swa_draft_pools, validate_fused_hicache_draft, build_hicache_draft_sidecars
  - `python/sglang/srt/speculative/base_spec_worker.py` modified +29/-0 (29 lines); hunks: -24,6 +24,7; -279,6 +280,24 @@ def _build_hicache_draft_plan(self) -> HiCacheDraftPlan:; symbols: HiCacheDraftMode, _build_hicache_draft_plan, init_hicache_draft_plan, _wait_for_fused_hicache_load
  - `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +14/-0 (14 lines); hunks: -125,6 +125,20 @@ def maybe_register_hicache_draft(; symbols: maybe_register_hicache_draft
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +5/-2
  - runtime: `python/sglang/srt/mem_cache/kv_cache_configurator.py` modified +47/-26; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +56/-0; `python/sglang/srt/speculative/base_spec_worker.py` modified +29/-0; `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +14/-0; `python/sglang/srt/mem_cache/kv_cache_dtype.py` modified +11/-0; `python/sglang/srt/speculative/dflash_worker_v2.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_muse_spark_unified_memory.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44554 - [Perf] [NVIDIA] muse-spark-open: Fuse pre-expert RMSNorm with static-scale NVFP4 quantization

- 链接: https://github.com/sgl-project/sglang/pull/44554
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh`, `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`；关联提交 `f2873f16136a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+109/-32，可读 patch 276 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +9/-2 (11 lines); hunks: -24,6 +24,7; -584,9 +585,15 @@ def prepare_input(; symbols: prepare_input，涉及 `prepare_input`；`python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` modified +59/-24 (83 lines); hunks: -6,11 +6,14; -38,6 +41,7 @@ struct NormFp4QuantParams {；`python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py` modified +41/-6 (47 lines); hunks: -1,7 +1,7; -48,9 +48,16 @@ def _jit_module(hidden_size: int, num_threads: int) -> Module:; symbols: _jit_module, _fused_norm_fp4_quant_jit, fused_norm_fp4_quant, fused_norm_fp4_quant_static，涉及 `_jit_module, _fused_norm_fp4_quant_jit, fused_norm_fp4_quant`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +9/-2 (11 lines); hunks: -24,6 +24,7; -584,9 +585,15 @@ def prepare_input(; symbols: prepare_input
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` modified +59/-24 (83 lines); hunks: -6,11 +6,14; -38,6 +41,7 @@ struct NormFp4QuantParams {
  - `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py` modified +41/-6 (47 lines); hunks: -1,7 +1,7; -48,9 +48,16 @@ def _jit_module(hidden_size: int, num_threads: int) -> Module:; symbols: _jit_module, _fused_norm_fp4_quant_jit, fused_norm_fp4_quant, fused_norm_fp4_quant_static
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +9/-2; `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh` modified +59/-24; `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py` modified +41/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh`, `python/sglang/kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46005 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with seven open InferenceX PRs

- 链接: https://github.com/sgl-project/sglang/pull/46005
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `02d244513871`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2331/-2004，可读 patch 7001 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +473/-425 (898 lines); hunks: -1,37 +1,47; -71,8 +81,8 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +473/-425 (898 lines); hunks: -1,37 +1,47; -71,8 +81,8 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +473/-425
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45462 - [Perf] moe: Preserve Marlin workspace and route-count budgets

- 链接: https://github.com/sgl-project/sglang/pull/45462
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`；关联提交 `8b9b992e417a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+1172/-225，可读 patch 2241 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +29/-7 (36 lines); hunks: -382,7 +382,8 @@ def _marlin_expert_outputs(; -416,7 +417,9 @@ def _marlin_expert_outputs(; symbols: _marlin_expert_outputs，涉及 `_marlin_expert_outputs`；`test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +76/-6 (82 lines); hunks: -76,6 +76,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_firs...; -85,7 +86,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_firs...; symbols: _post_expert_reference, test_post_expert_finalize_triton, test_post_expert_finalize_preserves_input_layout，涉及 `_post_expert_reference, test_post_expert_finalize_triton, test_post_expert_finalize_preserves_input_layout`；`python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py` modified +15/-10 (25 lines); hunks: -21,6 +21,7 @@ def _post_expert_norm_weighted_sum_kernel(; -55,7 +56,10 @@ def _post_expert_norm_weighted_sum_kernel(; symbols: _post_expert_norm_weighted_sum_kernel, fused_post_expert_norm_weighted_sum，涉及 `_post_expert_norm_weighted_sum_kernel, fused_post_expert_norm_weighted_sum`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +29/-7 (36 lines); hunks: -382,7 +382,8 @@ def _marlin_expert_outputs(; -416,7 +417,9 @@ def _marlin_expert_outputs(; symbols: _marlin_expert_outputs
  - `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +76/-6 (82 lines); hunks: -76,6 +76,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_firs...; -85,7 +86,7 @@ def _post_expert_reference(x, scores, weight, eps, weight_firs...; symbols: _post_expert_reference, test_post_expert_finalize_triton, test_post_expert_finalize_preserves_input_layout
  - `python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py` modified +15/-10 (25 lines); hunks: -21,6 +21,7 @@ def _post_expert_norm_weighted_sum_kernel(; -55,7 +56,10 @@ def _post_expert_norm_weighted_sum_kernel(; symbols: _post_expert_norm_weighted_sum_kernel, fused_post_expert_norm_weighted_sum
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +29/-7; `python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py` modified +15/-10
  - tests: `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +76/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/moe/test_muse_spark_routing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46388 - [Refactor] linker: Use dedicated configuration throughout linker setup

- 链接: https://github.com/sgl-project/sglang/pull/46388
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `3dfb166322ca`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+107/-59，可读 patch 427 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1/-1 (2 lines); hunks: -120,7 +120,7 @@ export const agentx = {；`python/sglang/srt/mem_cache/unified_cache/linker_factory.py` modified +44/-7 (51 lines); hunks: -4,8 +4,9; -21,19 +22,55; symbols: get_startup_linker_config, create_unified_cache_linker，涉及 `get_startup_linker_config, create_unified_cache_linker`；`python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py` modified +1/-19 (20 lines); hunks: -26,7 +26,6; -131,19 +130,6 @@ def _materialize_cpu_indices(indices: torch.Tensor) -> torc...; symbols: _materialize_cpu_indices, _parse_storage_extra_config, UMBPDirectLinker, __init__，涉及 `_materialize_cpu_indices, _parse_storage_extra_config, UMBPDirectLinker`；`python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py` modified +1/-9 (10 lines); hunks: -14,9 +14,6; -28,7 +25,6; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1/-1 (2 lines); hunks: -120,7 +120,7 @@ export const agentx = {
  - `python/sglang/srt/mem_cache/unified_cache/linker_factory.py` modified +44/-7 (51 lines); hunks: -4,8 +4,9; -21,19 +22,55; symbols: get_startup_linker_config, create_unified_cache_linker
  - `python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py` modified +1/-19 (20 lines); hunks: -26,7 +26,6; -131,19 +130,6 @@ def _materialize_cpu_indices(indices: torch.Tensor) -> torc...; symbols: _materialize_cpu_indices, _parse_storage_extra_config, UMBPDirectLinker, __init__
  - `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py` modified +1/-9 (10 lines); hunks: -14,9 +14,6; -28,7 +25,6; symbols: __init__
  - `python/sglang/srt/arg_groups/fields/memory.py` modified +3/-1 (4 lines); hunks: -226,7 +226,9 @@ class Memory(msgspec.Struct):; symbols: Memory, name
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1/-1
  - runtime: `python/sglang/srt/mem_cache/unified_cache/linker_factory.py` modified +44/-7; `python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py` modified +1/-19; `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py` modified +1/-9; `python/sglang/srt/arg_groups/fields/memory.py` modified +3/-1; `python/sglang/srt/mem_cache/registry.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/unified_cache/linker_factory.py`, `python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py`, `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46506 - [Doc] cookbook: Add MiniMax-M3.1-Flash AgentX launches and refresh with nine InferenceX PRs

- 链接: https://github.com/sgl-project/sglang/pull/46506
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `3f29ad11451c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+4026/-887，可读 patch 6689 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +154/-91 (245 lines); hunks: -1,47 +1,57; -120,7 +130,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +154/-91 (245 lines); hunks: -1,47 +1,57; -120,7 +130,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +154/-91
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46547 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with MiniMax-M3.1-Flash B200 / GB200 HiCache points

- 链接: https://github.com/sgl-project/sglang/pull/46547
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `d42e1ee7e10a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+273/-147，可读 patch 743 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +10/-15 (25 lines); hunks: -1,31 +1,26; -34,9 +29,9 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +10/-15 (25 lines); hunks: -1,31 +1,26; -34,9 +29,9 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +10/-15
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46807 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with DeepSeek-V4 B200 DSpark6 disagg and Muse Spark GB300 points

- 链接: https://github.com/sgl-project/sglang/pull/46807
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `359bfc1950b8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2318/-723，可读 patch 4237 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +563/-43 (606 lines); hunks: -1,52 +1,77; -738,7 +763,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +563/-43 (606 lines); hunks: -1,52 +1,77; -738,7 +763,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +563/-43
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46948 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 67de4b34

- 链接: https://github.com/sgl-project/sglang/pull/46948
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `61cf95442a19`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+558/-996，可读 patch 2268 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +36/-39 (75 lines); hunks: -1,36 +1,21; -39,38 +24,48 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +36/-39 (75 lines); hunks: -1,36 +1,21; -39,38 +24,48 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +36/-39
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47027 - [Doc] cookbook: Drop purged SemiAnalysis AgentX runs and refresh to InferenceX main 253c38bf

- 链接: https://github.com/sgl-project/sglang/pull/47027
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `830103398ac9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1831/-1272，可读 patch 4442 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +31/-41 (72 lines); hunks: -1,16 +1,36; -37,36 +57,6 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +31/-41 (72 lines); hunks: -1,16 +1,36; -37,36 +57,6 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +31/-41
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46990 - [Refactor] attention: Use typed KV views and shared layer routing

- 链接: https://github.com/sgl-project/sglang/pull/46990
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_spark.py`；关联提交 `d5bc823ad58a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 196 个文件，+3816/-2904，可读 patch 14352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` modified +2/-2 (4 lines); hunks: -393,8 +393,8 @@ def _fused_kv_store(; symbols: _fused_kv_store，涉及 `_fused_kv_store`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` modified +2/-2 (4 lines); hunks: -393,8 +393,8 @@ def _fused_kv_store(; symbols: _fused_kv_store
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -393,8 +393,8 @@ def _fused_kv_store(
-        k_cache = pool.get_key_buffer(self.layer_idx)
-        v_cache = pool.get_value_buffer(self.layer_idx)
+        k_cache = pool.layer_router.read(self.layer_idx).key()
+        v_cache = pool.layer_router.read(self.layer_idx).value()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47214 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 70a76017

- 链接: https://github.com/sgl-project/sglang/pull/47214
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `b069d22a9c37`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+800/-1995，可读 patch 4335 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +14/-412 (426 lines); hunks: -1,58 +1,38; -748,7 +728,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +14/-412 (426 lines); hunks: -1,58 +1,38; -748,7 +728,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +14/-412
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47300 - [Fix] TensorMatcher: keep symbol device/dtype options; use kDLGPU aliases

- 链接: https://github.com/sgl-project/sglang/pull/47300
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh`；关联提交 `f00cd37b4696`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 112 个文件，+272/-244，可读 patch 1826 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +1/-1 (2 lines); hunks: -134,7 +134,7 @@ struct MuseSparkAllGather {；`python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +1/-1 (2 lines); hunks: -536,7 +536,7 @@ struct MuseSparkAllGatherNormResidual {；`python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +1/-1 (2 lines); hunks: -311,7 +311,7 @@ struct NormGateKernel {；`python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh` modified +1/-1 (2 lines); hunks: -67,7 +67,7 @@ void muse_spark_row_sum(。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +1/-1 (2 lines); hunks: -134,7 +134,7 @@ struct MuseSparkAllGather {
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +1/-1 (2 lines); hunks: -536,7 +536,7 @@ struct MuseSparkAllGatherNormResidual {
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +1/-1 (2 lines); hunks: -311,7 +311,7 @@ struct NormGateKernel {
  - `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh` modified +1/-1 (2 lines); hunks: -67,7 +67,7 @@ void muse_spark_row_sum(
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +1/-1; `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +1/-1; `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +1/-1; `python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47394 - [Doc] [AMD] cookbook: Update Muse Spark Open MI355X AgentX recipe to the 1027 image

- 链接: https://github.com/sgl-project/sglang/pull/47394
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `975232c64dff`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+18/-5，可读 patch 39 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +18/-5 (23 lines); hunks: -445,10 +445,11 @@ python3 -m dynamo.sglang \; -479,9 +480,21 @@ python -m sglang.launch_server \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +18/-5 (23 lines); hunks: -445,10 +445,11 @@ python3 -m dynamo.sglang \; -479,9 +480,21 @@ python -m sglang.launch_server \
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +18/-5
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47422 - [Doc] [AMD] cookbook: Update muse-spark recipe 1030

- 链接: https://github.com/sgl-project/sglang/pull/47422
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `464187fa9529`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+34/-2，可读 patch 59 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +34/-2 (36 lines); hunks: -449,7 +449,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](h...; -487,9 +487,39 @@ python -m sglang.launch_server \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +34/-2 (36 lines); hunks: -449,7 +449,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](h...; -487,9 +487,39 @@ python -m sglang.launch_server \
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +34/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47464 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main ea8b3439

- 链接: https://github.com/sgl-project/sglang/pull/47464
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `9691e711cd03`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+797/-497，可读 patch 2059 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +504/-181 (685 lines); hunks: -1,16 +1,16; -20,18 +20,13 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +504/-181 (685 lines); hunks: -1,16 +1,16; -20,18 +20,13 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +504/-181
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47539 - [Doc] cookbook: Use latest image for Muse Spark Open deployment

- 链接: https://github.com/sgl-project/sglang/pull/47539
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`；关联提交 `93aefdf0c540`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+5/-5，可读 patch 24 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4 (8 lines); hunks: -51,10 +51,10 @@ export const config = {；`docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ tag: NEW。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4 (8 lines); hunks: -51,10 +51,10 @@ export const config = {
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ tag: NEW
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45360 - [Doc] cookbook: add Muse Spark unified memory control

- 链接: https://github.com/sgl-project/sglang/pull/45360
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`；关联提交 `05fb1c98ad06`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+21/-3，可读 patch 56 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +18/-2 (20 lines); hunks: -1,4 +1,4; -193,6 +193,18 @@ export const config = {；`docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-1 (4 lines); hunks: -20,7 +20,7 @@ The deployment panel can render a complete `docker run` comman...; -31,6 +31,8 @@ import { config } from "/src/snippets/configs/meta-models/muse...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +18/-2 (20 lines); hunks: -1,4 +1,4; -193,6 +193,18 @@ export const config = {
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-1 (4 lines); hunks: -20,7 +20,7 @@ The deployment panel can render a complete `docker run` comman...; -31,6 +31,8 @@ import { config } from "/src/snippets/configs/meta-models/muse...
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +18/-2; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45683 - [Feat] muse-spark: Infer hardware launch defaults and simplify cookbook recipes

- 链接: https://github.com/sgl-project/sglang/pull/45683
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `python/sglang/srt/arg_groups/muse_spark_hook.py`；关联提交 `98979301a188`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+355/-59，可读 patch 595 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +7/-41 (48 lines); hunks: -1,4 +1,5; -137,6 +138,7 @@ export const config = {；`python/sglang/srt/arg_groups/muse_spark_hook.py` modified +64/-2 (66 lines); hunks: -1,12 +1,18; -32,7 +38,7 @@ def _muse_spark_arch_of(hf_config: Any) -> str | None:; symbols: _muse_spark_arch_of, apply_muse_spark_env_defaults, _apply_muse_spark_launch_defaults，涉及 `_muse_spark_arch_of, apply_muse_spark_env_defaults, _apply_muse_spark_launch_defaults`；`docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +2/-0 (2 lines); hunks: -22,6 +22,8 @@ The deployment panel can render a complete `docker run` comman...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +7/-41 (48 lines); hunks: -1,4 +1,5; -137,6 +138,7 @@ export const config = {
  - `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +64/-2 (66 lines); hunks: -1,12 +1,18; -32,7 +38,7 @@ def _muse_spark_arch_of(hf_config: Any) -> str | None:; symbols: _muse_spark_arch_of, apply_muse_spark_env_defaults, _apply_muse_spark_launch_defaults
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +2/-0 (2 lines); hunks: -22,6 +22,8 @@ The deployment panel can render a complete `docker run` comman...
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +7/-41; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +2/-0
  - runtime: `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +64/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/muse_spark_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46724 - [Perf] [NVIDIA] muse-spark-open: Fuse MoE finalize with the 2shot_push all-reduce

- 链接: https://github.com/sgl-project/sglang/pull/46724
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`；关联提交 `1c1166ad04b8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+504/-134，可读 patch 899 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +29/-17 (46 lines); hunks: -56,32 +56,43 @@ def __init__(; -92,10 +103,6 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: __init__, uses_one_shot_push, can_fuse, uses_two_shot_push，涉及 `__init__, uses_one_shot_push, can_fuse`；`python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +473/-117 (590 lines); hunks: -30,6 +30,7; -104,6 +105,84 @@ def _store_multicast(ptr, a, b, c, d, *, loc=None, ip=None):; symbols: _store_multicast, _peer_store_atom, _peer_load_atom, _local_store_atom，涉及 `_store_multicast, _peer_store_atom, _peer_load_atom`；`python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py` modified +2/-0 (2 lines); hunks: -325,6 +325,8 @@ def forward_cute_dsl(; symbols: forward_cute_dsl，涉及 `forward_cute_dsl`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +29/-17 (46 lines); hunks: -56,32 +56,43 @@ def __init__(; -92,10 +103,6 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: __init__, uses_one_shot_push, can_fuse, uses_two_shot_push
  - `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +473/-117 (590 lines); hunks: -30,6 +30,7; -104,6 +105,84 @@ def _store_multicast(ptr, a, b, c, d, *, loc=None, ip=None):; symbols: _store_multicast, _peer_store_atom, _peer_load_atom, _local_store_atom
  - `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py` modified +2/-0 (2 lines); hunks: -325,6 +325,8 @@ def forward_cute_dsl(; symbols: forward_cute_dsl
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +29/-17; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +473/-117; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47619 - [CI] ci: Re-tier CUDA tests across base, extra, nightly, and weekly by importance

- 链接: https://github.com/sgl-project/sglang/pull/47619
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`；关联提交 `fa5580f6d0e9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 136 个文件，+211/-260，可读 patch 1479 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7；`test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1; `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/e2e/models/test_muse_spark_unified_memory.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47782 - [Refactor] kernels: Centralize GPU architecture queries in sglang.kernels.arch

- 链接: https://github.com/sgl-project/sglang/pull/47782
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py`, `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual_jit.py`；关联提交 `a133231d3140`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 96 个文件，+523/-449，可读 patch 2620 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +2/-6 (8 lines); hunks: -6,6 +6,7; -26,11 +27,6; symbols: _supports_clusters, _jit_module, all_gather_norm_residual_supported，涉及 `_supports_clusters, _jit_module, all_gather_norm_residual_supported`；`python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +5/-3 (8 lines); hunks: -34,6 +34,8; -506,10 +508,10 @@ def gather_slices_two_shot(; symbols: gather_slices_two_shot, _get_sm_version，涉及 `gather_slices_two_shot, _get_sm_version`；`python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` modified +2/-6 (8 lines); hunks: -15,6 +15,7; -28,11 +29,6 @@ def _experts_per_cta(tokens: int) -> int:; symbols: _experts_per_cta, _is_sm100_family, router_gemv_cute_eligible，涉及 `_experts_per_cta, _is_sm100_family, router_gemv_cute_eligible`；`python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -72,7 +73,7 @@ def gemm_ag_supported(; symbols: gemm_ag_supported，涉及 `gemm_ag_supported`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +2/-6 (8 lines); hunks: -6,6 +6,7; -26,11 +27,6; symbols: _supports_clusters, _jit_module, all_gather_norm_residual_supported
  - `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +5/-3 (8 lines); hunks: -34,6 +34,8; -506,10 +508,10 @@ def gather_slices_two_shot(; symbols: gather_slices_two_shot, _get_sm_version
  - `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` modified +2/-6 (8 lines); hunks: -15,6 +15,7; -28,11 +29,6 @@ def _experts_per_cta(tokens: int) -> int:; symbols: _experts_per_cta, _is_sm100_family, router_gemv_cute_eligible
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -72,7 +73,7 @@ def gemm_ag_supported(; symbols: gemm_ag_supported
  - `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual_jit.py` modified +2/-1 (3 lines); hunks: -16,6 +16,7; -184,7 +185,7 @@ def fused_norm_residual(; symbols: fused_norm_residual
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +2/-6; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +5/-3; `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py` modified +2/-6; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +2/-1; `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual_jit.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py`, `python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- 链接: https://github.com/sgl-project/sglang/pull/47731
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_spark_omni.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`；关联提交 `efdcb420c75e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 597 个文件，+1964/-2096，可读 patch 9318 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark_omni.py` modified +3/-5 (8 lines); hunks: -24,11 +24,8; -37,6 +34,7；`python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-5 (7 lines); hunks: -19,18 +19,15。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark_omni.py` modified +3/-5 (8 lines); hunks: -24,11 +24,8; -37,6 +34,7
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-5 (7 lines); hunks: -19,18 +19,15
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark_omni.py` modified +3/-5; `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark_omni.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- 链接: https://github.com/sgl-project/sglang/pull/47990
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/muse_spark_hook.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`；关联提交 `5bffd7427425`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 648 个文件，+1559/-3192，可读 patch 13111 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-1 (2 lines); hunks: -33,8 +33,8；`python/sglang/srt/arg_groups/muse_spark_hook.py` modified +3/-6 (9 lines); hunks: -5,15 +5,12。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-1 (2 lines); hunks: -33,8 +33,8
  - `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +3/-6 (9 lines); hunks: -5,15 +5,12
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-1; `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +3/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/arg_groups/muse_spark_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47929 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main c5e8b9b3 and revert #47560

- 链接: https://github.com/sgl-project/sglang/pull/47929
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `cd41d53d6983`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+5930/-5190，可读 patch 4465 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +404/-1044 (1448 lines); hunks: -1,36 +1,51; -146,9 +161,9 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +404/-1044 (1448 lines); hunks: -1,36 +1,51; -146,9 +161,9 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +404/-1044
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48087 - [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch

- 链接: https://github.com/sgl-project/sglang/pull/48087
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_spark_omni.py`；关联提交 `751fa99d7e9e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 134 个文件，+646/-672，可读 patch 2382 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark_omni.py` modified +1/-2 (3 lines); hunks: -24,8 +24,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark_omni.py` modified +1/-2 (3 lines); hunks: -24,8 +24,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/muse_spark_omni.py
@@ -24,8 +24,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark_omni.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47641 - [Perf] [NVIDIA] moe: One-warp-per-token CUDA MoE router for sigmoid, sqrtsoftplus and softmax routing

- 链接: https://github.com/sgl-project/sglang/pull/47641
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`；关联提交 `4494d682373e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+1554/-2694，可读 patch 4446 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +27/-19 (46 lines); hunks: -30,6 +30,10; -754,12 +758,14 @@ def backend_eligible(; symbols: backend_eligible, forward_jit，涉及 `backend_eligible, forward_jit`；`test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +16/-6 (22 lines); hunks: -59,17 +59,27 @@ def test_routing_matches_native(; symbols: test_routing_matches_native, test_jit_routing_is_bitwise_triton, test_jit_routing_matches_triton, _post_expert_reference，涉及 `test_routing_matches_native, test_jit_routing_is_bitwise_triton, test_jit_routing_matches_triton`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +27/-19 (46 lines); hunks: -30,6 +30,10; -754,12 +758,14 @@ def backend_eligible(; symbols: backend_eligible, forward_jit
  - `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +16/-6 (22 lines); hunks: -59,17 +59,27 @@ def test_routing_matches_native(; symbols: test_routing_matches_native, test_jit_routing_is_bitwise_triton, test_jit_routing_matches_triton, _post_expert_reference
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +27/-19
  - tests: `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +16/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/moe/test_muse_spark_routing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48392 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 57116fff

- 链接: https://github.com/sgl-project/sglang/pull/48392
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `e0274b7bebc0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+2441/-1411，可读 patch 5460 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1269/-339 (1608 lines); hunks: -1,51 +1,36; -83,6 +68,14 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1269/-339 (1608 lines); hunks: -1,51 +1,36; -83,6 +68,14 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +1269/-339
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47120 - [Fix] multimodal: Preserve strong identities across VLM caches

- 链接: https://github.com/sgl-project/sglang/pull/47120
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/muse_spark_omni.py`；关联提交 `7828f5670110`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 58 个文件，+1666/-465，可读 patch 3449 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +5/-3 (8 lines); hunks: -778,7 +778,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifact...; -823,9 +823,11 @@ async def _process_cached_images(self, image_data, input_te...; symbols: prepare_artifact_batch, _process_cached_images, process_mm_data_async，涉及 `prepare_artifact_batch, _process_cached_images, process_mm_data_async`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +5/-3 (8 lines); hunks: -778,7 +778,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifact...; -823,9 +823,11 @@ async def _process_cached_images(self, image_data, input_te...; symbols: prepare_artifact_batch, _process_cached_images, process_mm_data_async
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +5/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/muse_spark_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48053 - [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small

- 链接: https://github.com/sgl-project/sglang/pull/48053
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py`, `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`, `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`；关联提交 `29e9bbfa856f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 368 个文件，+387/-379，可读 patch 3363 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7；`test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7；`test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7；`test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: _routing_op，涉及 `_routing_op`。
- 代码 diff 细节:
  - `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7
  - `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7
  - `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7
  - `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: _routing_op
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +1/-1; `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py` modified +1/-1; `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +1/-1; `test/registered/kernels/ops/moe/test_muse_spark_routing.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py`, `test/registered/kernels/ops/gemm/test_muse_spark_router_gemv_cutedsl.py`, `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`, `test/registered/kernels/ops/moe/test_muse_spark_routing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48634 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 2ad2c9f9

- 链接: https://github.com/sgl-project/sglang/pull/48634
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `1305b1830a12`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1368/-217，可读 patch 2085 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-26 (58 lines); hunks: -1,36 +1,46; -707,7 +717,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-26 (58 lines); hunks: -1,36 +1,46; -707,7 +717,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-26
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48277 - [Doc] cookbook: Add TPU v7 to Muse Spark Open

- 链接: https://github.com/sgl-project/sglang/pull/48277
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`；关联提交 `5629a8f60d8d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+299/-2，可读 patch 337 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +75/-1 (76 lines); hunks: -7,9 +7,11; -58,6 +60,7 @@ export const config = {；`docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +224/-1 (225 lines); hunks: -20,7 +20,7 @@ The deployment panel can render a complete `docker run` comman...; -536,6 +536,229 @@ SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +75/-1 (76 lines); hunks: -7,9 +7,11; -58,6 +60,7 @@ export const config = {
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +224/-1 (225 lines); hunks: -20,7 +20,7 @@ The deployment panel can render a complete `docker run` comman...; -536,6 +536,229 @@ SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 \
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +75/-1; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +224/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48366 - [Refactor] kernels/diffusion/tests: Prune new dead code and make silently skipped tests run

- 链接: https://github.com/sgl-project/sglang/pull/48366
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `python/sglang/srt/models/muse_spark.py`；关联提交 `944549cb539f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 431 个文件，+5583/-13056，可读 patch 26749 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` modified +5/-4 (9 lines); hunks: -27,9 +27,6; -182,13 +179,17 @@ def _uses_gptq_int4_experts(; symbols: _uses_gptq_int4_experts, _split_bf16_router_supported, _use_split_bf16_router，涉及 `_uses_gptq_int4_experts, _split_bf16_router_supported, _use_split_bf16_router`；`python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +9/-65 (74 lines); hunks: -5,7 +5,7; -40,25 +40,6; symbols: _compute_normalized_scores, _select_expert_and_score, fused_muse_spark_routing_kernel_topk8, fused_muse_spark_routing_kernel，涉及 `_compute_normalized_scores, _select_expert_and_score, fused_muse_spark_routing_kernel_topk8`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` modified +5/-4 (9 lines); hunks: -27,9 +27,6; -182,13 +179,17 @@ def _uses_gptq_int4_experts(; symbols: _uses_gptq_int4_experts, _split_bf16_router_supported, _use_split_bf16_router
  - `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +9/-65 (74 lines); hunks: -5,7 +5,7; -40,25 +40,6; symbols: _compute_normalized_scores, _select_expert_and_score, fused_muse_spark_routing_kernel_topk8, fused_muse_spark_routing_kernel
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +5/-4; `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +9/-65
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark.py`, `python/sglang/kernels/ops/moe/muse_spark_routing.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48758 - [Refactor] utils: Move domain-dependent modules out of `srt.utils`

- 链接: https://github.com/sgl-project/sglang/pull/48758
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/muse_spark_hook.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`；关联提交 `93cfea6b12a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 185 个文件，+355/-380，可读 patch 2976 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-2 (4 lines); hunks: -19,6 +19,8; -33,8 +35,6；`python/sglang/srt/arg_groups/muse_spark_hook.py` modified +1/-1 (2 lines); hunks: -9,8 +9,8。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-2 (4 lines); hunks: -19,6 +19,8; -33,8 +35,6
  - `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +1/-1 (2 lines); hunks: -9,8 +9,8
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +2/-2; `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/arg_groups/muse_spark_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_navit.py`, `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/models/muse_spark_omni.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` modified +3/-2 (5 lines); hunks: -81,6 +81,7; -94,8 +95,8；`python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-1 (3 lines); hunks: -27,7 +27,8；`python/sglang/srt/layers/muse_spark/muse_spark_navit.py` modified +2/-1 (3 lines); hunks: -22,8 +22,9; symbols: pad_navit_for_unaligned_cpu_tp，涉及 `pad_navit_for_unaligned_cpu_tp`；`python/sglang/srt/models/muse_spark_omni.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -35,7 +36,7; symbols: _run_dp_sharded_encode，涉及 `_run_dp_sharded_encode`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` modified +3/-2 (5 lines); hunks: -81,6 +81,7; -94,8 +95,8
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-1 (3 lines); hunks: -27,7 +27,8
  - `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` modified +2/-1 (3 lines); hunks: -22,8 +22,9; symbols: pad_navit_for_unaligned_cpu_tp
  - `python/sglang/srt/models/muse_spark_omni.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -35,7 +36,7; symbols: _run_dp_sharded_encode
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +1/-1 (2 lines); hunks: -35,7 +35,7
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +3/-2; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +2/-1; `python/sglang/srt/layers/muse_spark/muse_spark_navit.py` modified +2/-1; `python/sglang/srt/models/muse_spark_omni.py` modified +2/-1; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_navit.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48857 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main ce35bc93

- 链接: https://github.com/sgl-project/sglang/pull/48857
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `d6eb6aa7fe5b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+4890/-2482，可读 patch 5193 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-34 (53 lines); hunks: -1,47 +1,32; -2207,10 +2192,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-34 (53 lines); hunks: -1,47 +1,32; -2207,10 +2192,10 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-34
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48399 - [Refactor] env: Dispatch on the GPU architecture instead of env vars that restate it

- 链接: https://github.com/sgl-project/sglang/pull/48399
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `python/sglang/srt/models/muse_spark.py`；关联提交 `27bc1a0615b6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 111 个文件，+494/-717，可读 patch 3440 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1108,7 +1108,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-1 (1 lines); hunks: -1168,7 +1168,6 @@ export SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1108,7 +1108,7 @@ def __init__(; symbols: __init__
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-1 (1 lines); hunks: -1168,7 +1168,6 @@ export SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/muse_spark.py
@@ -1108,7 +1108,7 @@ def __init__(
-        if is_cuda() and envs.SGLANG_ENABLE_MUSE_SPARK_FINALIZE_AR.get():
+        if is_cuda():
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -1168,7 +1168,6 @@ export SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK
-SGLANG_ENABLE_MUSE_SPARK_FINALIZE_AR=1 \
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +1/-1
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47129 - [Perf] [NVIDIA] muse-spark: Bound B200 projection dispatch and allocator compilation

- 链接: https://github.com/sgl-project/sglang/pull/47129
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/srt/models/muse_spark.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`；关联提交 `0ced08c3dbaa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+270/-30，可读 patch 462 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: TestMuseSparkProjectionSupport, setUp, supported, test_b200_tp8_token_and_output_boundaries，涉及 `TestMuseSparkProjectionSupport, setUp, supported`；`python/sglang/srt/models/muse_spark.py` modified +12/-2 (14 lines); hunks: -549,7 +549,10 @@ def __init__(; -813,7 +816,14 @@ def _forward_experts(; symbols: __init__, _forward_experts，涉及 `__init__, _forward_experts`；`python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +7/-0 (7 lines); hunks: -32,6 +32,7; -75,6 +76,12 @@ def gemm_ag_supported(; symbols: gemm_ag_supported，涉及 `gemm_ag_supported`。
- 代码 diff 细节:
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: TestMuseSparkProjectionSupport, setUp, supported, test_b200_tp8_token_and_output_boundaries
  - `python/sglang/srt/models/muse_spark.py` modified +12/-2 (14 lines); hunks: -549,7 +549,10 @@ def __init__(; -813,7 +816,14 @@ def _forward_experts(; symbols: __init__, _forward_experts
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +7/-0 (7 lines); hunks: -32,6 +32,7; -75,6 +76,12 @@ def gemm_ag_supported(; symbols: gemm_ag_supported
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` added +83/-0
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +12/-2; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +7/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48638 - [Perf] [NVIDIA] moe: Add an opt-in persistent MXFP4 decode MoE kernel for Kimi-K3.1

- 链接: https://github.com/sgl-project/sglang/pull/48638
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh`；关联提交 `773fac6d3c31`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 21 个文件，+2238/-178，可读 patch 2713 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` modified +2/-1 (3 lines); hunks: -15,12 +15,13。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` modified +2/-1 (3 lines); hunks: -15,12 +15,13
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh
@@ -15,12 +15,13 @@
-#include <sgl_kernel/mbarrier.cuh>
+#include <sgl_kernel/ptx/barrier.cuh>
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49087 - [Doc] [AMD] cookbook: Update Muse Spark Open MI355X AgentX recipe to the 1106 image

- 链接: https://github.com/sgl-project/sglang/pull/49087
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `391f4e6f1751`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+11/-30，可读 patch 76 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +11/-30 (41 lines); hunks: -451,9 +451,9 @@ python3 -m dynamo.sglang \; -488,54 +488,35 @@ python -m sglang.launch_server \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +11/-30 (41 lines); hunks: -451,9 +451,9 @@ python3 -m dynamo.sglang \; -488,54 +488,35 @@ python -m sglang.launch_server \
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +11/-30
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #49260 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 0d7f94e7

- 链接: https://github.com/sgl-project/sglang/pull/49260
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `2f42565fd2cc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+835/-529，可读 patch 3020 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +16/-21 (37 lines); hunks: -1,31 +1,26; -702,7 +697,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +16/-21 (37 lines); hunks: -1,31 +1,26; -702,7 +697,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +16/-21
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48942 - [Refactor] jit: Unify FP32 activation functions in sgl_kernel/activation.cuh

- 链接: https://github.com/sgl-project/sglang/pull/48942
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`；关联提交 `ff762d62f8d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 37 个文件，+477/-323，可读 patch 1723 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +6/-13 (19 lines); hunks: -13,6 +13,7; -29,14 +30,6。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +6/-13 (19 lines); hunks: -13,6 +13,7; -29,14 +30,6
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +6/-13
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47371 - [Feat] [AMD] muse-spark: Add the ROCm day0 implementation

- 链接: https://github.com/sgl-project/sglang/pull/47371
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py`, `python/sglang/kernels/ops/layernorm/_muse_spark_tuning.py`, `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate.py`, `python/sglang/kernels/ops/layernorm/muse_spark_norm_residual.py`, `python/sglang/kernels/ops/moe/muse_spark_routing.py` 等 30 个文件；关联提交 `418f4db7debc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 92 个文件，+18869/-126，可读 patch 19938 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark_omni.py` modified +22/-0 (22 lines); hunks: -3,6 +3,7; -38,6 +39,8; symbols: _run_dp_sharded_encode, post_load_weights, load_weights, text_weights，涉及 `_run_dp_sharded_encode, post_load_weights, load_weights`；`python/sglang/srt/models/muse_spark.py` modified +8/-1 (9 lines); hunks: -95,7 +95,7; -1649,6 +1649,13 @@ def post_load_weights(self) -> None:; symbols: post_load_weights，涉及 `post_load_weights`；`python/sglang/srt/rocm_muse_spark/model.py` added +2246/-0 (2246 lines); hunks: -0,0 +1,2246; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head, _is_rocm，涉及 `MuseSpark1xLogitsProcessor, __init__, _compute_lm_head`；`python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: _EnvFlag, __init__, get, _Envs，涉及 `_EnvFlag, __init__, get`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark_omni.py` modified +22/-0 (22 lines); hunks: -3,6 +3,7; -38,6 +39,8; symbols: _run_dp_sharded_encode, post_load_weights, load_weights, text_weights
  - `python/sglang/srt/models/muse_spark.py` modified +8/-1 (9 lines); hunks: -95,7 +95,7; -1649,6 +1649,13 @@ def post_load_weights(self) -> None:; symbols: post_load_weights
  - `python/sglang/srt/rocm_muse_spark/model.py` added +2246/-0 (2246 lines); hunks: -0,0 +1,2246; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head, _is_rocm
  - `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: _EnvFlag, __init__, get, _Envs
  - `python/sglang/srt/rocm_muse_spark/muse_moe_triton.py` added +864/-0 (864 lines); hunks: -0,0 +1,864; symbols: _fp4_e2m1_to_f32, fused_moe_gemm_kernel, _splitk_silu_mul_kernel, finalize_norm_weighted_sum_kernel
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark_omni.py` modified +22/-0; `python/sglang/srt/models/muse_spark.py` modified +8/-1; `python/sglang/srt/rocm_muse_spark/model.py` added +2246/-0; `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` added +899/-0; `python/sglang/srt/rocm_muse_spark/muse_moe_triton.py` added +864/-0; `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` added +436/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark_omni.py`, `python/sglang/srt/models/muse_spark.py`, `python/sglang/srt/rocm_muse_spark/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49365 - [Refactor] custom-ar-v2: Single-word push epoch and consume-style pull semaphores

- 链接: https://github.com/sgl-project/sglang/pull/49365
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py`, `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` 等 8 个文件；关联提交 `2f209ae03427`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+518/-631，可读 patch 2642 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +0/-4 (4 lines); hunks: -1,7 +1,6; -23,7 +22,6 @@ def setUp(self):; symbols: setUp, supported, test_communicator_and_workspace_fallbacks，涉及 `setUp, supported, test_communicator_and_workspace_fallbacks`；`python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +2/-1 (3 lines); hunks: -107,7 +107,8 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: can_fuse, controller_count, validate，涉及 `can_fuse, controller_count, validate`；`python/sglang/srt/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1152,7 +1152,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +28/-19 (47 lines); hunks: -82,13 +82,26 @@ def uint32_ptr():; -949,12 +962,11 @@ def kernel(; symbols: uint32_ptr, _commit_epoch, _store_multicast, kernel，涉及 `uint32_ptr, _commit_epoch, _store_multicast`。
- 代码 diff 细节:
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +0/-4 (4 lines); hunks: -1,7 +1,6; -23,7 +22,6 @@ def setUp(self):; symbols: setUp, supported, test_communicator_and_workspace_fallbacks
  - `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +2/-1 (3 lines); hunks: -107,7 +107,8 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: can_fuse, controller_count, validate
  - `python/sglang/srt/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1152,7 +1152,7 @@ def __init__(; symbols: __init__
  - `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +28/-19 (47 lines); hunks: -82,13 +82,26 @@ def uint32_ptr():; -949,12 +962,11 @@ def kernel(; symbols: uint32_ptr, _commit_epoch, _store_multicast, kernel
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +7/-25 (32 lines); hunks: -12,13 +12,12 @@ namespace sglang {; -36,18 +35,6 @@ SGL_DEVICE fp32x2_t fma_pair(fp32x2_t a, fp32x2_t b, fp32x2_t...
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +0/-4
  - runtime: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +2/-1; `python/sglang/srt/models/muse_spark.py` modified +1/-1; `python/sglang/kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py` modified +28/-19; `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +7/-25; `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +7/-22; `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +2/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49787 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main a0f8080c

- 链接: https://github.com/sgl-project/sglang/pull/49787
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `b4ef5cc9b52d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1415/-647，可读 patch 3475 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +45/-29 (74 lines); hunks: -1,26 +1,26; -156,10 +156,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +45/-29 (74 lines); hunks: -1,26 +1,26; -156,10 +156,10 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +45/-29
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #49704 - [Perf] [AMD] muse-spark: Prefill and decode optimization

- 链接: https://github.com/sgl-project/sglang/pull/49704
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/rocm_muse_spark/attention_kv_write.py`, `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip`, `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py`, `python/sglang/srt/rocm_muse_spark/model.py`, `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` 等 7 个文件；关联提交 `e54831471af2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 41 个文件，+3143/-4165，可读 patch 8345 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py` modified +37/-19 (56 lines); hunks: -1,4 +1,4; -18,12 +18,14; symbols: _Args, _FillArgs, _hip_lib, _check，涉及 `_Args, _FillArgs, _hip_lib`；`python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip` modified +41/-14 (55 lines); hunks: -1,13 +1,15; -18,7 +20,8；`python/sglang/srt/rocm_muse_spark/router_pooler.py` modified +15/-1 (16 lines); hunks: -34,12 +34,26; symbols: can_share_router_pooler, can_route_fp8_joint，涉及 `can_share_router_pooler, can_route_fp8_joint`；`python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +9/-6 (15 lines); hunks: -22,6 +22,7; -31,13 +32,15 @@ def _has_module(name: str) -> bool:; symbols: _has_module，涉及 `_has_module`。
- 代码 diff 细节:
  - `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py` modified +37/-19 (56 lines); hunks: -1,4 +1,4; -18,12 +18,14; symbols: _Args, _FillArgs, _hip_lib, _check
  - `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip` modified +41/-14 (55 lines); hunks: -1,13 +1,15; -18,7 +20,8
  - `python/sglang/srt/rocm_muse_spark/router_pooler.py` modified +15/-1 (16 lines); hunks: -34,12 +34,26; symbols: can_share_router_pooler, can_route_fp8_joint
  - `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +9/-6 (15 lines); hunks: -22,6 +22,7; -31,13 +32,15 @@ def _has_module(name: str) -> bool:; symbols: _has_module
  - `python/sglang/srt/rocm_muse_spark/model.py` modified +9/-5 (14 lines); hunks: -356,7 +356,7 @@ def _compute_sliding_window(config, layer_idx: int) -> int |...; -394,7 +394,7 @@ def _get_tgemm():; symbols: _compute_sliding_window, _get_tgemm, _aiter_tuned_moe_projections, __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py` modified +37/-19; `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip` modified +41/-14; `python/sglang/srt/rocm_muse_spark/router_pooler.py` modified +15/-1; `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +9/-6; `python/sglang/srt/rocm_muse_spark/model.py` modified +9/-5; `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/rocm_muse_spark/finalize_allreduce.py`, `python/sglang/srt/rocm_muse_spark/finalize_allreduce.hip`, `python/sglang/srt/rocm_muse_spark/router_pooler.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48947 - [Perf] layernorm_sp: Add --layernorm-sp-min-tokens to run small extend passes replicated

- 链接: https://github.com/sgl-project/sglang/pull/48947
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_spark.py`；关联提交 `a8ff99485354`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+176/-22，可读 patch 354 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` modified +10/-6 (16 lines); hunks: -1222,7 +1222,11 @@ def forward(; -1312,15 +1316,15 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` modified +10/-6 (16 lines); hunks: -1222,7 +1222,11 @@ def forward(; -1312,15 +1316,15 @@ def forward(; symbols: forward
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +10/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50081 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main f4c7f821

- 链接: https://github.com/sgl-project/sglang/pull/50081
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `3df70c309ba3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2955/-1046，可读 patch 2216 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-6 (27 lines); hunks: -1,26 +1,41。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-6 (27 lines); hunks: -1,26 +1,41
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-6
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #50289 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 8f29d8dc

- 链接: https://github.com/sgl-project/sglang/pull/50289
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `6d2d13a1c457`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+471/-300，可读 patch 1687 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +182/-29 (211 lines); hunks: -1,41 +1,41; -689,7 +689,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +182/-29 (211 lines); hunks: -1,41 +1,41; -689,7 +689,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +182/-29
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #49382 - [Refactor] custom-ar-v2: Share one symmetric workspace per group

- 链接: https://github.com/sgl-project/sglang/pull/49382
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py`, `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py`, `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py`, `python/sglang/srt/models/muse_spark.py` 等 6 个文件；关联提交 `410e64bb847a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+1463/-879，可读 patch 3831 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +85/-47 (132 lines); hunks: -1,80 +1,117; -84,8 +121,8 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: FinalizePushWorkspace, __init__, slot_bytes, _slot_stride_bytes，涉及 `FinalizePushWorkspace, __init__, slot_bytes`；`python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` modified +59/-17 (76 lines); hunks: -4,8 +4,8; -20,33 +20,75; symbols: reserve_projection_workspace, muse_workspace, gemm_local，涉及 `reserve_projection_workspace, muse_workspace, gemm_local`；`python/sglang/srt/models/muse_spark.py` modified +21/-20 (41 lines); hunks: -50,6 +50,7; -554,10 +555,7 @@ def __init__(; symbols: __init__, _reduce_and_unpool, _forward_experts, forward，涉及 `__init__, _reduce_and_unpool, _forward_experts`；`test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +11/-10 (21 lines); hunks: -1,13 +1,14; -17,11 +18,10; symbols: TestMuseSparkProjectionSupport, setUp, supported, test_dtype_shape_and_layout_fallbacks，涉及 `TestMuseSparkProjectionSupport, setUp, supported`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +85/-47 (132 lines); hunks: -1,80 +1,117; -84,8 +121,8 @@ def can_fuse(self, tp_group, num_tokens: int) -> bool:; symbols: FinalizePushWorkspace, __init__, slot_bytes, _slot_stride_bytes
  - `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` modified +59/-17 (76 lines); hunks: -4,8 +4,8; -20,33 +20,75; symbols: reserve_projection_workspace, muse_workspace, gemm_local
  - `python/sglang/srt/models/muse_spark.py` modified +21/-20 (41 lines); hunks: -50,6 +50,7; -554,10 +555,7 @@ def __init__(; symbols: __init__, _reduce_and_unpool, _forward_experts, forward
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +11/-10 (21 lines); hunks: -1,13 +1,14; -17,11 +18,10; symbols: TestMuseSparkProjectionSupport, setUp, supported, test_dtype_shape_and_layout_fallbacks
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +9/-18 (27 lines); hunks: -1,7 +1,7; -27,8 +27,8; symbols: _jit_module, gemm_ag_supported, all_gather
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/communication/muse_spark_finalize_workspace.py` modified +85/-47; `python/sglang/srt/layers/communication/muse_spark_gemm_ag.py` modified +59/-17; `python/sglang/srt/models/muse_spark.py` modified +21/-20; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +9/-18; `python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py` modified +7/-12
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +11/-10
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50510 - [CI] disaggregation: Drop sglang-router from CUDA CI and the NPU PD tests

- 链接: https://github.com/sgl-project/sglang/pull/50510
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`；关联提交 `fdd71fe520da`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+15/-480，可读 patch 568 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +0/-1 (1 lines); hunks: -112,7 +112,6 @@ def tearDownClass(cls):; symbols: tearDownClass, flush_cache_for_spec_benchmark，涉及 `tearDownClass, flush_cache_for_spec_benchmark`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +0/-1 (1 lines); hunks: -112,7 +112,6 @@ def tearDownClass(cls):; symbols: tearDownClass, flush_cache_for_spec_benchmark
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_muse_spark_12_b300_pd.py
@@ -112,7 +112,6 @@ def tearDownClass(cls):
-        # The mini-LB does not expose flush_cache. Clear both worker caches.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +0/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50671 - [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router

- 链接: https://github.com/sgl-project/sglang/pull/50671
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`；关联提交 `b947a615f62b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 170 个文件，+2180/-4980，可读 patch 7906 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4 (8 lines); hunks: -190,10 +190,10 @@ export const config = {；`docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-18 (36 lines); hunks: -853,8 +853,8 @@ export const agentx = {; -1006,8 +1006,8 @@ export const agentx = {；`docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +7/-7 (14 lines); hunks: -43,7 +43,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -1100,16 +1100,16 @@ CUDA_VISIBLE_DEVICES=4,5,6,7 sglang serve \；`python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results，涉及 `_start_sidecar_server, _add_metrics_routes, metrics_handler`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4 (8 lines); hunks: -190,10 +190,10 @@ export const config = {
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-18 (36 lines); hunks: -853,8 +853,8 @@ export const agentx = {; -1006,8 +1006,8 @@ export const agentx = {
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +7/-7 (14 lines); hunks: -43,7 +43,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -1100,16 +1100,16 @@ CUDA_VISIBLE_DEVICES=4,5,6,7 sglang serve \
  - `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results
  - `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-spark.jsx` modified +4/-4; `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-18; `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +7/-7
  - runtime: `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271; `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38; `python/sglang/srt/entrypoints/engine.py` modified +2/-22; `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1; `python/sglang/srt/entrypoints/server_utils.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/entrypoints/grpc_server.py`, `python/sglang/srt/entrypoints/openai/protocol.py`, `python/sglang/srt/entrypoints/engine.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50766 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 8ab57a81

- 链接: https://github.com/sgl-project/sglang/pull/50766
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `e0cf330b24e9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+504/-1082，可读 patch 2635 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-23 (41 lines); hunks: -1,41 +1,36; -160,7 +155,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-23 (41 lines); hunks: -1,41 +1,36; -160,7 +155,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-23
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #50764 - [Refactor] comm: Route the remaining inline Lamport markers through LamportTrait

- 链接: https://github.com/sgl-project/sglang/pull/50764
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`；关联提交 `a0d169e8d083`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+10/-23，可读 patch 101 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +4/-13 (17 lines); hunks: -26,6 +26,7 @@ struct Params {; -42,22 +43,12 @@ SGL_DEVICE void push_local_slice(const Params& params, uint3...；`python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +3/-9 (12 lines); hunks: -26,6 +26,7 @@ using device::distributed::EpochCounter;; -58,13 +59,7 @@ __global__ __launch_bounds__(kBlock) void all_gather_kernel(c...。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +4/-13 (17 lines); hunks: -26,6 +26,7 @@ struct Params {; -42,22 +43,12 @@ SGL_DEVICE void push_local_slice(const Params& params, uint3...
  - `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +3/-9 (12 lines); hunks: -26,6 +26,7 @@ using device::distributed::EpochCounter;; -58,13 +59,7 @@ __global__ __launch_bounds__(kBlock) void all_gather_kernel(c...
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh` modified +4/-13; `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh` modified +3/-9
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50747 - [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX Muse Spark Open MXFP4 DFlash2 curve on MI35x

- 链接: https://github.com/sgl-project/sglang/pull/50747
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`；关联提交 `4009bc1be59f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+154/-0，可读 patch 166 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: TestMuseSparkAgentXMI35x, test_agentx_point，涉及 `TestMuseSparkAgentXMI35x, test_agentx_point`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: TestMuseSparkAgentXMI35x, test_agentx_point
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` added +48/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50874 - [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check

- 链接: https://github.com/sgl-project/sglang/pull/50874
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`；关联提交 `31e55a512052`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 972 个文件，+2408/-5845，可读 patch 18337 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +4/-2 (6 lines); hunks: -13,7 +13,7; -27,7 +27,9；`test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py` modified +2/-2 (4 lines); hunks: -19,7 +19,7; -41,7 +41,7；`.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +4/-2 (6 lines); hunks: -13,7 +13,7; -27,7 +27,9
  - `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py` modified +2/-2 (4 lines); hunks: -19,7 +19,7; -41,7 +41,7
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +4/-2; `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py` modified +2/-2
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51116 - [Refactor] muse-spark: Delete unreachable kernels and dispatch modes

- 链接: https://github.com/sgl-project/sglang/pull/51116
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `python/sglang/srt/rocm_muse_spark/base_fused_op.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`；关联提交 `add961dab2c0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+7/-330，可读 patch 427 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +0/-134 (134 lines); hunks: -399,92 +399,6 @@ def fused_muse_spark_routing_kernel(; -614,54 +528,6 @@ def pack_topk_ids_native(; symbols: fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, pack_topk_ids_native, fused_muse_spark_routing_hip_op，涉及 `fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, pack_topk_ids_native`；`python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +0/-134 (134 lines); hunks: -401,92 +401,6 @@ def fused_muse_spark_routing_kernel(; -601,54 +515,6 @@ def fused_muse_spark_routing_op(; symbols: fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, fused_muse_spark_routing_op, fused_muse_spark_routing_hip_op，涉及 `fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, fused_muse_spark_routing_op`；`python/sglang/srt/rocm_muse_spark/base_fused_op.py` modified +7/-55 (62 lines); hunks: -22,20 +22,6; -44,21 +30,13 @@ class FusedOpBackend(Enum):; symbols: set_fused_op_mode, get_fused_op_mode, FusedOpBackend, _is_hip，涉及 `set_fused_op_mode, get_fused_op_mode, FusedOpBackend`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +0/-134 (134 lines); hunks: -399,92 +399,6 @@ def fused_muse_spark_routing_kernel(; -614,54 +528,6 @@ def pack_topk_ids_native(; symbols: fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, pack_topk_ids_native, fused_muse_spark_routing_hip_op
  - `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +0/-134 (134 lines); hunks: -401,92 +401,6 @@ def fused_muse_spark_routing_kernel(; -601,54 +515,6 @@ def fused_muse_spark_routing_op(; symbols: fused_muse_spark_routing_kernel, fused_muse_spark_routing_kernel_hip_tile, fused_muse_spark_routing_op, fused_muse_spark_routing_hip_op
  - `python/sglang/srt/rocm_muse_spark/base_fused_op.py` modified +7/-55 (62 lines); hunks: -22,20 +22,6; -44,21 +30,13 @@ class FusedOpBackend(Enum):; symbols: set_fused_op_mode, get_fused_op_mode, FusedOpBackend, _is_hip
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/moe/muse_spark_routing.py` modified +0/-134; `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +0/-134; `python/sglang/srt/rocm_muse_spark/base_fused_op.py` modified +7/-55
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/moe/muse_spark_routing.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`, `python/sglang/srt/rocm_muse_spark/base_fused_op.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49749 - [CI] [AMD] muse-spark: Add a MI35x nightly MMMU accuracy gate

- 链接: https://github.com/sgl-project/sglang/pull/49749
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py`；关联提交 `dd7daa931174`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+168/-0，可读 patch 190 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py` added +153/-0 (153 lines); hunks: -0,0 +1,153; symbols: TestMuseSparkMXFP4MMMUEvalMI35x, test_muse_spark_mxfp4_mmmu_accuracy，涉及 `TestMuseSparkMXFP4MMMUEvalMI35x, test_muse_spark_mxfp4_mmmu_accuracy`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py` added +153/-0 (153 lines); hunks: -0,0 +1,153; symbols: TestMuseSparkMXFP4MMMUEvalMI35x, test_muse_spark_mxfp4_mmmu_accuracy
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py` added +153/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/accuracy/mi35x/test_muse_spark_mxfp4_mmmu_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51074 - [Refactor] server_args: Remove deprecated flags, choice values and environment variables

- 链接: https://github.com/sgl-project/sglang/pull/51074
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`；关联提交 `7946e589c54d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 392 个文件，+1478/-2385，可读 patch 10590 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-2 (3 lines); hunks: -19,7 +19,6; -447,7 +446,7 @@ def _load_video_processor_config(; symbols: _load_video_processor_config, make_preprocess_config，涉及 `_load_video_processor_config, make_preprocess_config`；`python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +2/-25 (27 lines); hunks: -22,35 +22,12; -699,7 +676,7 @@ def forward_native(; symbols: _EnvFlag, __init__, get, _Envs，涉及 `_EnvFlag, __init__, get`；`docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1 (2 lines); hunks: -485,7 +485,7 @@ python -m sglang.launch_server \。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-2 (3 lines); hunks: -19,7 +19,6; -447,7 +446,7 @@ def _load_video_processor_config(; symbols: _load_video_processor_config, make_preprocess_config
  - `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +2/-25 (27 lines); hunks: -22,35 +22,12; -699,7 +676,7 @@ def forward_native(; symbols: _EnvFlag, __init__, get, _Envs
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1 (2 lines); hunks: -485,7 +485,7 @@ python -m sglang.launch_server \
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +1/-2; `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py` modified +2/-25
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/fused_muse_spark_routing.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50707 - [Feat] [AMD] muse-spark: Add gfx1250 support

- 链接: https://github.com/sgl-project/sglang/pull/50707
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv`, `python/sglang/srt/rocm_muse_spark/expert_placement.py`, `python/sglang/srt/rocm_muse_spark/fused_norm_gate.py`, `python/sglang/srt/rocm_muse_spark/fused_op_tuning.py`, `python/sglang/srt/rocm_muse_spark/model.py` 等 10 个文件；关联提交 `da395ae0913a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+8038/-178，可读 patch 5890 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv` added +14/-0 (14 lines); hunks: -0,0 +1,14；`python/sglang/srt/rocm_muse_spark/sequence_parallel.py` modified +576/-20 (596 lines); hunks: -13,15 +13,25; -32,6 +42,7; symbols: SPShape, sp_shape, sp_shard，涉及 `SPShape, sp_shape, sp_shard`；`python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +410/-0 (410 lines); hunks: -14,6 +14,7; -42,13 +43,42 @@ def _has_module(name: str) -> bool:; symbols: _has_module, _is_gfx1250, run_a4w4, prepare_gfx1250_a8w4_weights，涉及 `_has_module, _is_gfx1250, run_a4w4`；`python/sglang/srt/rocm_muse_spark/model.py` modified +293/-48 (341 lines); hunks: -13,6 +13,7; -73,21 +74,26; symbols: _compute_lm_head, _compute_sliding_window, _prefill_tuned_gemms, _per_head_norm，涉及 `_compute_lm_head, _compute_sliding_window, _prefill_tuned_gemms`。
- 代码 diff 细节:
  - `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv` added +14/-0 (14 lines); hunks: -0,0 +1,14
  - `python/sglang/srt/rocm_muse_spark/sequence_parallel.py` modified +576/-20 (596 lines); hunks: -13,15 +13,25; -32,6 +42,7; symbols: SPShape, sp_shape, sp_shard
  - `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +410/-0 (410 lines); hunks: -14,6 +14,7; -42,13 +43,42 @@ def _has_module(name: str) -> bool:; symbols: _has_module, _is_gfx1250, run_a4w4, prepare_gfx1250_a8w4_weights
  - `python/sglang/srt/rocm_muse_spark/model.py` modified +293/-48 (341 lines); hunks: -13,6 +13,7; -73,21 +74,26; symbols: _compute_lm_head, _compute_sliding_window, _prefill_tuned_gemms, _per_head_norm
  - `python/sglang/srt/rocm_muse_spark/expert_placement.py` added +272/-0 (272 lines); hunks: -0,0 +1,272; symbols: plan_swaps, plan_swaps_joint, _source_slots, _move_experts
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv` added +14/-0; `python/sglang/srt/rocm_muse_spark/sequence_parallel.py` modified +576/-20; `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py` modified +410/-0; `python/sglang/srt/rocm_muse_spark/model.py` modified +293/-48; `python/sglang/srt/rocm_muse_spark/expert_placement.py` added +272/-0; `python/sglang/srt/rocm_muse_spark/muse_moe_triton.py` modified +132/-27
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/rocm_muse_spark/configs/gfx1250_tp8_ep8_a8w4_local_ids_fmoe.csv`, `python/sglang/srt/rocm_muse_spark/sequence_parallel.py`, `python/sglang/srt/rocm_muse_spark/mxfp4_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- 链接: https://github.com/sgl-project/sglang/pull/50106
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json`；关联提交 `b1970bc473cf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 139 个文件，+1357/-137，可读 patch 1738 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json` added +12/-0 (12 lines); hunks: -0,0 +1,12；`python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json` added +8/-0 (8 lines); hunks: -0,0 +1,8；`python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json` added +4/-0 (4 lines); hunks: -0,0 +1,4。
- 代码 diff 细节:
  - `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json` added +12/-0 (12 lines); hunks: -0,0 +1,12
  - `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json` added +8/-0 (8 lines); hunks: -0,0 +1,8
  - `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json` added +4/-0 (4 lines); hunks: -0,0 +1,4
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json` added +12/-0; `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json` added +8/-0; `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json` added +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Spark-Open-816B-A42B.json`, `python/sglang/cli/_commands/amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51504 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main df623226

- 链接: https://github.com/sgl-project/sglang/pull/51504
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `b6d4389a7797`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+951/-644，可读 patch 3042 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-24 (43 lines); hunks: -1,36 +1,31; -688,7 +683,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-24 (43 lines); hunks: -1,36 +1,31; -688,7 +683,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +19/-24
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #49216 - [Fix] muse-spark: Honor decrypted config in architecture probe

- 链接: https://github.com/sgl-project/sglang/pull/49216
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/muse_spark_hook.py`；关联提交 `561329a0e669`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-0，可读 patch 16 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +4/-0 (4 lines); hunks: -43,11 +43,15 @@ def apply_muse_spark_env_defaults(server_args: Any) -> None:; symbols: apply_muse_spark_env_defaults，涉及 `apply_muse_spark_env_defaults`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +4/-0 (4 lines); hunks: -43,11 +43,15 @@ def apply_muse_spark_env_defaults(server_args: Any) -> None:; symbols: apply_muse_spark_env_defaults
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/muse_spark_hook.py
@@ -43,11 +43,15 @@ def apply_muse_spark_env_defaults(server_args: Any) -> None:
+    config_kwargs = {}
+    if cfg.decrypted_config_file and cfg.decrypted_config_file.strip():
+        config_kwargs["_configuration_file"] = cfg.decrypted_config_file.strip()
+        **config_kwargs,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/muse_spark_hook.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/muse_spark_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50354 - [Feat] [AMD] tlx: Add the vendored gfx950 TLX GEMM and Muse MoE kernels on stock Triton via uTLX

- 链接: https://github.com/sgl-project/sglang/pull/50354
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py`, `python/sglang/srt/rocm_muse_spark/model.py`；关联提交 `2ff46c5979d1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+30098/-28，可读 patch 3113 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/rocm_muse_spark/model.py` modified +119/-25 (144 lines); hunks: -3,7 +3,8; -49,12 +50,16; symbols: _is_rocm, _moe_backend, _want_triton_moe, _want_fused_moe，涉及 `_is_rocm, _moe_backend, _want_triton_moe`；`python/sglang/srt/rocm_muse_spark/fused_norm_residual.py` modified +33/-0 (33 lines); hunks: -18,6 +18,7; -27,6 +28,8; symbols: _fused_norm_residual_config, forward_triton，涉及 `_fused_norm_residual_config, forward_triton`。
- 代码 diff 细节:
  - `python/sglang/srt/rocm_muse_spark/model.py` modified +119/-25 (144 lines); hunks: -3,7 +3,8; -49,12 +50,16; symbols: _is_rocm, _moe_backend, _want_triton_moe, _want_fused_moe
  - `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py` modified +33/-0 (33 lines); hunks: -18,6 +18,7; -27,6 +28,8; symbols: _fused_norm_residual_config, forward_triton
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/rocm_muse_spark/model.py` modified +119/-25; `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py` modified +33/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/rocm_muse_spark/model.py`, `python/sglang/srt/rocm_muse_spark/fused_norm_residual.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50065 - [Feat] muse_spark: Support expert TP (`--ep-size 1`) for NVFP4 checkpoints

- 链接: https://github.com/sgl-project/sglang/pull/50065
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py`, `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, `python/sglang/srt/models/muse_spark.py`, `test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py`；关联提交 `1b85fbdb4ea3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+277/-8，可读 patch 427 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +82/-0 (82 lines); hunks: -26,9 +26,11; -96,6 +98,7 @@ def __init__(; symbols: __init__, _forward_marlin, forward，涉及 `__init__, _forward_marlin, forward`；`python/sglang/srt/models/muse_spark.py` modified +61/-8 (69 lines); hunks: -480,15 +480,28 @@ def __init__(; -597,18 +610,21 @@ def __init__(; symbols: __init__, _copy_expert_stack, _shard_expert_intermediate，涉及 `__init__, _copy_expert_stack, _shard_expert_intermediate`；`python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +28/-0 (28 lines); hunks: -25,6 +25,7; -101,8 +102,12 @@ def __init__(; symbols: __init__, weight_loader, forward, _forward_trtllm，涉及 `__init__, weight_loader, forward`；`test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _reference, _permute, test_expert_tp_finalize_fallback_matches_unsharded, fake_all_reduce，涉及 `_reference, _permute, test_expert_tp_finalize_fallback_matches_unsharded`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +82/-0 (82 lines); hunks: -26,9 +26,11; -96,6 +98,7 @@ def __init__(; symbols: __init__, _forward_marlin, forward
  - `python/sglang/srt/models/muse_spark.py` modified +61/-8 (69 lines); hunks: -480,15 +480,28 @@ def __init__(; -597,18 +610,21 @@ def __init__(; symbols: __init__, _copy_expert_stack, _shard_expert_intermediate
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +28/-0 (28 lines); hunks: -25,6 +25,7; -101,8 +102,12 @@ def __init__(; symbols: __init__, weight_loader, forward, _forward_trtllm
  - `test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _reference, _permute, test_expert_tp_finalize_fallback_matches_unsharded, fake_all_reduce
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +19/-0 (19 lines); hunks: -1184,3 +1184,22 @@ python -m sglang.launch_server \
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +82/-0; `python/sglang/srt/models/muse_spark.py` modified +61/-8; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +28/-0
  - tests: `test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py` added +86/-0
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +19/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/moe/test_muse_spark_expert_tp_finalize.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52550 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 1f8cf90a

- 链接: https://github.com/sgl-project/sglang/pull/52550
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `e6366d62087d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+2606/-1659，可读 patch 6502 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +420/-1004 (1424 lines); hunks: -1,31 +1,36; -161,10 +166,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +420/-1004 (1424 lines); hunks: -1,31 +1,36; -161,10 +166,10 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +420/-1004
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53052 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main ad39ddd2

- 链接: https://github.com/sgl-project/sglang/pull/53052
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `b323e8e6e3aa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2206/-3041，可读 patch 982 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +26/-16 (42 lines); hunks: -1,36 +1,46; -707,7 +717,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +26/-16 (42 lines); hunks: -1,36 +1,46; -707,7 +717,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +26/-16
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #51760 - [Doc] [AMD] cookbook: Muse Spark Open MI355X HiCache frees out-of-window SWA slots

- 链接: https://github.com/sgl-project/sglang/pull/51760
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `a8fa697343fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-0，可读 patch 17 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-0 (3 lines); hunks: -454,6 +454,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](h...; -498,6 +499,8 @@ python -m sglang.launch_server \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-0 (3 lines); hunks: -454,6 +454,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](h...; -498,6 +499,8 @@ python -m sglang.launch_server \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -454,6 +454,7 @@ DFlash V2 on MI355X, measured in [SemiAnalysis InferenceX](https://inferencex.se
+- **SWA slot reuse.** The HiCache flags set `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`, which frees SWA KV slots that have left the sliding window, so the SWA pool no l
@@ -498,6 +499,8 @@ python -m sglang.launch_server \
+SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1 \
+HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 \
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +3/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53390 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main 90afb027

- 链接: https://github.com/sgl-project/sglang/pull/53390
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `e49df2e59890`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2577/-3802，可读 patch 6142 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-16 (37 lines); hunks: -1,47 +1,52。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-16 (37 lines); hunks: -1,47 +1,52
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +21/-16
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #51524 - [CI] [AMD] ci: Run 122 more kernel tests per PR on AMD, as CUDA does

- 链接: https://github.com/sgl-project/sglang/pull/51524
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py`；关联提交 `db8c562023fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 126 个文件，+268/-128，可读 patch 1615 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +2/-1 (3 lines); hunks: -5,9 +5,10。
- 代码 diff 细节:
  - `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +2/-1 (3 lines); hunks: -5,9 +5,10
- 关键代码摘录:

```diff
diff -- test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py
@@ -5,9 +5,10 @@
-from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
+register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_muse_spark_qk_norm_rope_store.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52743 - [Feat] [AMD] kernels: Add a TLX kernel backend and move the TLX kernels into their operator groups

- 链接: https://github.com/sgl-project/sglang/pull/52743
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/rocm_muse_spark/model.py`；关联提交 `38eae8b0574e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+153/-825，可读 patch 1206 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/rocm_muse_spark/model.py` modified +1/-1 (2 lines); hunks: -231,7 +231,7 @@ def _run_tlx_moe(; symbols: _run_tlx_moe，涉及 `_run_tlx_moe`。
- 代码 diff 细节:
  - `python/sglang/srt/rocm_muse_spark/model.py` modified +1/-1 (2 lines); hunks: -231,7 +231,7 @@ def _run_tlx_moe(; symbols: _run_tlx_moe
- 关键代码摘录:

```diff
diff -- python/sglang/srt/rocm_muse_spark/model.py
@@ -231,7 +231,7 @@ def _run_tlx_moe(
-        from sglang.kernels.tlx_ops.kernels.moe.gfx950 import moe
+        from sglang.kernels.ops.moe.tlx_moe import moe
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/rocm_muse_spark/model.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/rocm_muse_spark/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45520 - [Fix] [NVIDIA] modelopt-nvfp4: Resolve the MoE runner once per layer, on the worker's GPU

- 链接: https://github.com/sgl-project/sglang/pull/45520
- 状态/时间: merged / 2026-11-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`；关联提交 `2814704596e0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 21 个文件，+1490/-115，可读 patch 2126 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-25 (33 lines); hunks: -31,13 +31,13; -55,15 +55,6; symbols: _resolve_moe_runner_backend, _DirectDispatcher, __init__，涉及 `_resolve_moe_runner_backend, _DirectDispatcher, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-25 (33 lines); hunks: -31,13 +31,13; -55,15 +55,6; symbols: _resolve_moe_runner_backend, _DirectDispatcher, __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +8/-25
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53890 - [Fix] muse-spark: Isolate vision encoding from language sequence parallelism

- 链接: https://github.com/sgl-project/sglang/pull/53890
- 状态/时间: merged / 2026-11-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_spark_omni.py`；关联提交 `d9e84d9769f0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+6/-4，可读 patch 24 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark_omni.py` modified +6/-4 (10 lines); hunks: -36,7 +36,7; -285,9 +285,11 @@ def _encode_vision(self, inputs: list[torch.Tensor]) -> tor...; symbols: _encode_vision，涉及 `_encode_vision`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark_omni.py` modified +6/-4 (10 lines); hunks: -36,7 +36,7; -285,9 +285,11 @@ def _encode_vision(self, inputs: list[torch.Tensor]) -> tor...; symbols: _encode_vision
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark_omni.py` modified +6/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53988 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main a76d56f2

- 链接: https://github.com/sgl-project/sglang/pull/53988
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `7258c2c8c0da`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1632/-580，可读 patch 3273 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +235/-65 (300 lines); hunks: -1,46 +1,31; -694,12 +679,187 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +235/-65 (300 lines); hunks: -1,46 +1,31; -694,12 +679,187 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +235/-65
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #54054 - [Doc] cookbook: Render AgentX sidecar-mode launches with their pinned srt-slurm

- 链接: https://github.com/sgl-project/sglang/pull/54054
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `135daf6d5a25`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+249/-349，可读 patch 1166 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +12/-15 (27 lines); hunks: -1,6 +1,6; -9,28 +9,23 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +12/-15 (27 lines); hunks: -1,6 +1,6; -9,28 +9,23 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +12/-15
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53186 - [Perf] [NVIDIA] mem_cache: Support the HND KV layout in the MHA KV writers and HiCache

- 链接: https://github.com/sgl-project/sglang/pull/53186
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py`, `python/sglang/srt/models/muse_spark.py`；关联提交 `e2eb414ab83a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+455/-36，可读 patch 772 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` modified +3/-0 (3 lines); hunks: -398,6 +398,9 @@ def _fused_kv_store(; symbols: _fused_kv_store，涉及 `_fused_kv_store`；`python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py` modified +39/-17 (56 lines); hunks: -34,8 +34,8 @@ def _qk_rms_norm_fwd_kernel(; -49,6 +49,7 @@ def _qk_rms_norm_fwd_kernel(; symbols: _qk_rms_norm_fwd_kernel, _store_kv, cast，涉及 `_qk_rms_norm_fwd_kernel, _store_kv, cast`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` modified +3/-0 (3 lines); hunks: -398,6 +398,9 @@ def _fused_kv_store(; symbols: _fused_kv_store
  - `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py` modified +39/-17 (56 lines); hunks: -34,8 +34,8 @@ def _qk_rms_norm_fwd_kernel(; -49,6 +49,7 @@ def _qk_rms_norm_fwd_kernel(; symbols: _qk_rms_norm_fwd_kernel, _store_kv, cast
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +3/-0; `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py` modified +39/-17
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_spark.py`, `python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #50244 - [Perf] DFLASH: Verify top-k sampled batches on the all-gathered top-k support (opt-in)

- 链接: https://github.com/sgl-project/sglang/pull/50244
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_muse_spark_unified_memory.py`；关联提交 `6a7eb7f2b66b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+1163/-18，可读 patch 1366 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +30/-4 (34 lines); hunks: -7,6 +7,8; -17,7 +19,8; symbols: TestMuseSparkUnifiedMemory, setUpClass, test_gsm8k, TestMuseSparkUnifiedMemorySparseVerify，涉及 `TestMuseSparkUnifiedMemory, setUpClass, test_gsm8k`；`python/sglang/kernels/ops/speculative/dflash_sparse_verify.py` added +339/-0 (339 lines); hunks: -0,0 +1,339; symbols: shard_topk_width, _pack_shard_topk_kernel, _merge_support_kernel, _support_probs，涉及 `shard_topk_width, _pack_shard_topk_kernel, _merge_support_kernel`；`python/sglang/srt/speculative/dflash_sparse_verify.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: DFlashSparseVerify, __init__, create, eligible，涉及 `DFlashSparseVerify, __init__, create`；`python/sglang/srt/speculative/dflash_worker_v2.py` modified +80/-10 (90 lines); hunks: -86,6 +86,10; -799,6 +803,14 @@ def __init__(; symbols: __init__, dump_info_records, clear_info_records, sparse_verify_ct，涉及 `__init__, dump_info_records, clear_info_records`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +30/-4 (34 lines); hunks: -7,6 +7,8; -17,7 +19,8; symbols: TestMuseSparkUnifiedMemory, setUpClass, test_gsm8k, TestMuseSparkUnifiedMemorySparseVerify
  - `python/sglang/kernels/ops/speculative/dflash_sparse_verify.py` added +339/-0 (339 lines); hunks: -0,0 +1,339; symbols: shard_topk_width, _pack_shard_topk_kernel, _merge_support_kernel, _support_probs
  - `python/sglang/srt/speculative/dflash_sparse_verify.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: DFlashSparseVerify, __init__, create, eligible
  - `python/sglang/srt/speculative/dflash_worker_v2.py` modified +80/-10 (90 lines); hunks: -86,6 +86,10; -799,6 +803,14 @@ def __init__(; symbols: __init__, dump_info_records, clear_info_records, sparse_verify_ct
  - `python/sglang/srt/managers/scheduler_components/internal_state.py` modified +11/-0 (11 lines); hunks: -132,6 +132,17 @@ def _add_speculative(self, state: Dict[str, Any]) -> None:; symbols: _add_speculative, _add_dflash_sparse_verify, _add_step_times
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_muse_spark_unified_memory.py` modified +30/-4
  - runtime: `python/sglang/kernels/ops/speculative/dflash_sparse_verify.py` added +339/-0; `python/sglang/srt/speculative/dflash_sparse_verify.py` added +214/-0; `python/sglang/srt/speculative/dflash_worker_v2.py` modified +80/-10; `python/sglang/srt/managers/scheduler_components/internal_state.py` modified +11/-0; `python/sglang/kernels/ops/sampling/topk.py` modified +6/-4; `python/sglang/srt/environ.py` modified +6/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_muse_spark_unified_memory.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50828 - [Refactor] jit: Share quant helpers, drop dead code, specialize JIT modules and move host checks to TensorMatcher

- 链接: https://github.com/sgl-project/sglang/pull/50828
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh`, `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py`, `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`；关联提交 `063b1e168835`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 58 个文件，+1458/-2703，可读 patch 5899 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +145/-183 (328 lines); hunks: -1,5 +1,5; -43,18 +43,17 @@ struct NormGateParams {；`python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py` modified +38/-32 (70 lines); hunks: -18,8 +18,27; -28,24 +47,11 @@ def _jit_module(dtype: torch.dtype, head_dim: int) -> Module:; symbols: _jit_module, precompile_rms_norm_gate, _grouped_gate_view，涉及 `_jit_module, precompile_rms_norm_gate, _grouped_gate_view`；`test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +27/-0 (27 lines); hunks: -27,12 +27,39 @@ def _bf16_module(module):; symbols: _bf16_module, _prebuild_norm_gate, test_rms_norm_gate_matches_native，涉及 `_bf16_module, _prebuild_norm_gate, test_rms_norm_gate_matches_native`。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +145/-183 (328 lines); hunks: -1,5 +1,5; -43,18 +43,17 @@ struct NormGateParams {
  - `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py` modified +38/-32 (70 lines); hunks: -18,8 +18,27; -28,24 +47,11 @@ def _jit_module(dtype: torch.dtype, head_dim: int) -> Module:; symbols: _jit_module, precompile_rms_norm_gate, _grouped_gate_view
  - `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +27/-0 (27 lines); hunks: -27,12 +27,39 @@ def _bf16_module(module):; symbols: _bf16_module, _prebuild_norm_gate, test_rms_norm_gate_matches_native
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh` modified +145/-183; `python/sglang/kernels/ops/layernorm/muse_spark_norm_gate_jit.py` modified +38/-32
  - tests: `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py` modified +27/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/layernorm/test_muse_spark_norm_ops.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52182 - [Perf] [NVIDIA] muse-spark: Add a Hopper (H200) serving path with W4A16 MoE, fused attention and prefill SP

- 链接: https://github.com/sgl-project/sglang/pull/52182
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`, `docs/src/snippets/configs/meta-models/muse-spark.jsx`, `python/sglang/kernels/jit/csrc/muse_spark/THIRD_PARTY_NOTICES`, `python/sglang/kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh`, `python/sglang/kernels/jit/csrc/muse_spark/extend_attention.cuh` 等 34 个文件；关联提交 `90d13ce5d801`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 40 个文件，+9912/-85，可读 patch 10867 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_spark.py` modified +511/-24 (535 lines); hunks: -17,6 +17,8; -35,6 +37,9; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head，涉及 `MuseSpark1xLogitsProcessor, __init__, _compute_lm_head`；`python/sglang/srt/layers/muse_spark/muse_spark_sp_experts.py` added +414/-0 (414 lines); hunks: -0,0 +1,414; symbols: max_tokens, _symmetric, SymmetricAllocationFailed, SPExpertBuffers，涉及 `max_tokens, _symmetric, SymmetricAllocationFailed`；`python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +381/-2 (383 lines); hunks: -14,6 +14,8; -29,6 +31,10; symbols: _rows_kernel, _route_kernel, _trtllm_bf16_moe_supported, _triton_bf16_moe_supported，涉及 `_rows_kernel, _route_kernel, _trtllm_bf16_moe_supported`；`python/sglang/srt/layers/muse_spark/fused/glue.py` added +328/-0 (328 lines); hunks: -0,0 +1,328; symbols: _on_hopper, hopper_kernels_enabled, sliced_projection_gpu, _row_split_group，涉及 `_on_hopper, hopper_kernels_enabled, sliced_projection_gpu`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_spark.py` modified +511/-24 (535 lines); hunks: -17,6 +17,8; -35,6 +37,9; symbols: MuseSpark1xLogitsProcessor, __init__, _compute_lm_head
  - `python/sglang/srt/layers/muse_spark/muse_spark_sp_experts.py` added +414/-0 (414 lines); hunks: -0,0 +1,414; symbols: max_tokens, _symmetric, SymmetricAllocationFailed, SPExpertBuffers
  - `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +381/-2 (383 lines); hunks: -14,6 +14,8; -29,6 +31,10; symbols: _rows_kernel, _route_kernel, _trtllm_bf16_moe_supported, _triton_bf16_moe_supported
  - `python/sglang/srt/layers/muse_spark/fused/glue.py` added +328/-0 (328 lines); hunks: -0,0 +1,328; symbols: _on_hopper, hopper_kernels_enabled, sliced_projection_gpu, _row_split_group
  - `test/registered/unit/layers/muse_spark/test_muse_spark_dynamic_guests.py` added +190/-0 (190 lines); hunks: -0,0 +1,190; symbols: _Group, __init__, TestMuseSparkDynamicGuests, _prepare
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +511/-24; `python/sglang/srt/layers/muse_spark/muse_spark_sp_experts.py` added +414/-0; `python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py` modified +381/-2; `python/sglang/srt/layers/muse_spark/fused/glue.py` added +328/-0; `python/sglang/srt/layers/muse_spark/muse_spark_dynamic_guests.py` added +189/-0; `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py` modified +137/-2
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_dynamic_guests.py` added +190/-0; `test/registered/unit/layers/muse_spark/test_muse_spark_fused_w4a16_runtime.py` added +160/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/muse_spark/test_muse_spark_dynamic_guests.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_fused_w4a16_runtime.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55065 - [Doc] cookbook: Add GLM-5.3-Flash AgentX launches and refresh SemiAnalysis AgentX lanes

- 链接: https://github.com/sgl-project/sglang/pull/55065
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `21b83e264aa2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+5754/-1156，可读 patch 2875 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +122/-283 (405 lines); hunks: -1,32 +1,37; -859,9 +864,9 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +122/-283 (405 lines); hunks: -1,32 +1,37; -859,9 +864,9 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +122/-283
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #54331 - [Refactor] cleanup: Remove dead code left by recent refactors, with no behavior change

- 链接: https://github.com/sgl-project/sglang/pull/54331
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/muse_spark/muse_spark_layers.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/layers.py`；关联提交 `918b20cc1a62`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 129 个文件，+31/-1605，可读 patch 2940 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/muse_spark/muse_spark_layers.py` modified +0/-5 (5 lines); hunks: -149,11 +149,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection，涉及 `forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection`；`python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +0/-2 (2 lines); hunks: -90,7 +90,6 @@ def _least_distortion_fit(; -152,7 +151,6 @@ def find_resize_target(; symbols: _least_distortion_fit, find_resize_target，涉及 `_least_distortion_fit, find_resize_target`；`python/sglang/srt/rocm_muse_spark/layers.py` modified +0/-5 (5 lines); hunks: -114,11 +114,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection，涉及 `forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/muse_spark/muse_spark_layers.py` modified +0/-5 (5 lines); hunks: -149,11 +149,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +0/-2 (2 lines); hunks: -90,7 +90,6 @@ def _least_distortion_fit(; -152,7 +151,6 @@ def find_resize_target(; symbols: _least_distortion_fit, find_resize_target
  - `python/sglang/srt/rocm_muse_spark/layers.py` modified +0/-5 (5 lines); hunks: -114,11 +114,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, MuseSpark1xResidualConnection, MuseSpark1xNormPreservingResidualConnection
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/muse_spark/muse_spark_layers.py` modified +0/-5; `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +0/-2; `python/sglang/srt/rocm_muse_spark/layers.py` modified +0/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/muse_spark/muse_spark_layers.py`, `python/sglang/srt/multimodal/processors/muse_spark_omni.py`, `python/sglang/srt/rocm_muse_spark/layers.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55336 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3 H200, DSV4.1 B300, Kimi-K3.1-Pro GB300)

- 链接: https://github.com/sgl-project/sglang/pull/55336
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `e452d7d5da3f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2029/-1149，可读 patch 4277 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-8 (26 lines); hunks: -1,26 +1,36。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-8 (26 lines); hunks: -1,26 +1,36
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +18/-8
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53957 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/53957
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`；关联提交 `22a8bda2c80b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1259 个文件，+1284/-1284，可读 patch 11371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7；`test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestMuseSparkProjectionSupport，涉及 `TestMuseSparkProjectionSupport`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7; symbols: TestMuseSparkProjectionSupport
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_muse_spark_12_b300_pd.py` modified +1/-1; `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_muse_spark_12_b300_pd.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54533 - [Perf] dflash: Optimize the DFlash draft step by fusing small kernels

- 链接: https://github.com/sgl-project/sglang/pull/54533
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/communication/muse_spark_all_gather.py`, `python/sglang/srt/models/muse_spark.py`, `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`；关联提交 `6c1f608323c5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+317/-17，可读 patch 521 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +17/-0 (17 lines); hunks: -75,6 +75,23 @@ def test_communicator_and_workspace_fallbacks(self):; symbols: test_communicator_and_workspace_fallbacks, test_all_gather_bounds_and_fallbacks, supported，涉及 `test_communicator_and_workspace_fallbacks, test_all_gather_bounds_and_fallbacks, supported`；`python/sglang/srt/models/muse_spark.py` modified +9/-0 (9 lines); hunks: -2173,6 +2173,15 @@ def post_load_weights(self) -> None:; symbols: post_load_weights，涉及 `post_load_weights`；`python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +14/-0 (14 lines); hunks: -88,6 +88,20 @@ def gemm_ag_supported(; symbols: gemm_ag_supported, all_gather_supported, all_gather，涉及 `gemm_ag_supported, all_gather_supported, all_gather`。
- 代码 diff 细节:
  - `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +17/-0 (17 lines); hunks: -75,6 +75,23 @@ def test_communicator_and_workspace_fallbacks(self):; symbols: test_communicator_and_workspace_fallbacks, test_all_gather_bounds_and_fallbacks, supported
  - `python/sglang/srt/models/muse_spark.py` modified +9/-0 (9 lines); hunks: -2173,6 +2173,15 @@ def post_load_weights(self) -> None:; symbols: post_load_weights
  - `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +14/-0 (14 lines); hunks: -88,6 +88,20 @@ def gemm_ag_supported(; symbols: gemm_ag_supported, all_gather_supported, all_gather
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py` modified +17/-0
  - runtime: `python/sglang/srt/models/muse_spark.py` modified +9/-0; `python/sglang/kernels/ops/communication/muse_spark_all_gather.py` modified +14/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/muse_spark/test_muse_spark_projection_support.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #56104 - [Doc] [AMD] cookbook: Update Muse Spark Open MI355X AgentX recipe to the 1205 image

- 状态/时间: merged / 2026-12-08T00:02:43Z

MI355X 上 Muse Spark Open 的 AgentX 配方切换了 ROCm 镜像。复现时把 12 月 5 日构建与对应启动命令配套使用，分开对照旧镜像的结果。该修改位于部署手册。

`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261205` · [改动源码: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`](https://github.com/sgl-project/sglang/blob/51d9f3de389d77052ddfd6640dfb0b36e3b12fe7/docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx) · [完整补丁 77 行，1 个文件，+27/−8](https://github.com/sgl-project/sglang/pull/56104/files)

### PR #56102 - [Chore] srt: Remove unread module variables and fix test patches that reach nothing

- 状态/时间: merged / 2026-12-08T00:19:49Z

本次清理删除未被读取的模块变量，其中包含 ROCm Muse Spark 模型，并修复 mock 了无调用对象的测试。FCFS 驱逐测试直接执行准入后再次访问前缀的场景。应按实际行为重跑测试，旧 mock 通过不能证明相应代码曾被执行。

`def test_a_prefix_touched_after_admission_outlives_the_admitted_one(self):` · [改动源码: `test/registered/unit/mem_cache/test_fcfs_waiting_prefix_refresh.py`](https://github.com/sgl-project/sglang/blob/da2ffad9445918c1eb549fcd4bf1b08cbcd13607/test/registered/unit/mem_cache/test_fcfs_waiting_prefix_refresh.py) · [完整补丁 744 行，35 个文件，+23/−115](https://github.com/sgl-project/sglang/pull/56102/files)

### PR #54921 - [Perf] [AMD] muse-spark/moe: Pick faster routed-expert MoE tiles for EP4 verify and BF16 prefill on gfx950 (Hyperloom)

- 链接: https://github.com/sgl-project/sglang/pull/54921
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py`；关联提交 `878e6f1f4366`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+76/-27，可读 patch 136 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +23/-22 (45 lines); hunks: -50,6 +50,11 @@ def _require_flydsl():; -88,32 +93,28 @@ def _pick_flydsl_config(M: int, topk: int, E: int, mxfp4: bo...; symbols: _require_flydsl, _pick_flydsl_config，涉及 `_require_flydsl, _pick_flydsl_config`。
- 代码 diff 细节:
  - `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +23/-22 (45 lines); hunks: -50,6 +50,11 @@ def _require_flydsl():; -88,32 +93,28 @@ def _pick_flydsl_config(M: int, topk: int, E: int, mxfp4: bo...; symbols: _require_flydsl, _pick_flydsl_config
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +23/-22
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56356 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 RTX PRO 6000, GLM-5.3 B300 / H200)

- 链接: https://github.com/sgl-project/sglang/pull/56356
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `7f61bb6e6291`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2258/-389，可读 patch 3761 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +285/-119 (404 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +285/-119 (404 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +285/-119
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55538 - [Perf] multimodal: Cast pixel values to the model dtype before transport

- 链接: https://github.com/sgl-project/sglang/pull/55538
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/muse_spark_omni.py`；关联提交 `d78464bf61bc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+331/-11，可读 patch 525 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +12/-4 (16 lines); hunks: -684,6 +684,7 @@ class MuseSpark1xOmniMultimodalProcessor(; -768,6 +769,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifact...; symbols: MuseSpark1xOmniMultimodalProcessor, prepare_artifact_batch, _preprocess_media，涉及 `MuseSpark1xOmniMultimodalProcessor, prepare_artifact_batch, _preprocess_media`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +12/-4 (16 lines); hunks: -684,6 +684,7 @@ class MuseSpark1xOmniMultimodalProcessor(; -768,6 +769,7 @@ def prepare_artifact_batch(self, entries: list[MediaArtifact...; symbols: MuseSpark1xOmniMultimodalProcessor, prepare_artifact_batch, _preprocess_media
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/muse_spark_omni.py` modified +12/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/muse_spark_omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55133 - [Perf] [AMD] muse-spark: Use the BM32 BN64 verify tile for the BF16 MoE layers up to 320 rows

- 链接: https://github.com/sgl-project/sglang/pull/55133
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py`；关联提交 `5e2f86e1805f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+68/-7，可读 patch 99 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +3/-3 (6 lines); hunks: -50,9 +50,9 @@ def _require_flydsl():; symbols: _require_flydsl, _pick_flydsl_config，涉及 `_require_flydsl, _pick_flydsl_config`。
- 代码 diff 细节:
  - `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +3/-3 (6 lines); hunks: -50,9 +50,9 @@ def _require_flydsl():; symbols: _require_flydsl, _pick_flydsl_config
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/rocm_muse_spark/muse_moe_flydsl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56672 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 H200 concurrency points, Muse Spark GB300 on main)

- 链接: https://github.com/sgl-project/sglang/pull/56672
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `3d3b1897043c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+678/-130，可读 patch 1294 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-32 (64 lines); hunks: -1,13 +1,18; -20,7 +25,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-32 (64 lines); hunks: -1,13 +1,18; -20,7 +25,7 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +32/-32
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56564 - [Fix] [AMD] muse-spark: Serve Muse Spark on MI455X (gfx1250) without launch-script environment

- 链接: https://github.com/sgl-project/sglang/pull/56564
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx`；关联提交 `1238600b4dd2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+72/-17，可读 patch 156 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +53/-1 (54 lines); hunks: -1,6 +1,6; -540,6 +540,58 @@ SGLANG_USE_AITER_AG=0 \；`python/sglang/srt/layers/attention/aiter_backend.py` modified +10/-7 (17 lines); hunks: -1138,7 +1138,7 @@ def __init__(; -1147,14 +1147,12 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/environ.py` modified +3/-0 (3 lines); hunks: -2662,6 +2662,9 @@ class Envs:; symbols: Envs，涉及 `Envs`。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +53/-1 (54 lines); hunks: -1,6 +1,6; -540,6 +540,58 @@ SGLANG_USE_AITER_AG=0 \
  - `python/sglang/srt/layers/attention/aiter_backend.py` modified +10/-7 (17 lines); hunks: -1138,7 +1138,7 @@ def __init__(; -1147,14 +1147,12 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/environ.py` modified +3/-0 (3 lines); hunks: -2662,6 +2662,9 @@ class Envs:; symbols: Envs
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` modified +53/-1
  - runtime: `python/sglang/srt/layers/attention/aiter_backend.py` modified +10/-7; `python/sglang/srt/environ.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/environ.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57025 - [CI] [AMD] agentx: Sync nightly recipes with InferenceX main

- 链接: https://github.com/sgl-project/sglang/pull/57025
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`；关联提交 `23288252ab85`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+31/-32，可读 patch 197 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +3/-7 (10 lines); hunks: -1,10 +1,10; -21,9 +21,6; symbols: test_agentx_point，涉及 `test_agentx_point`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +3/-7 (10 lines); hunks: -1,10 +1,10; -21,9 +21,6; symbols: test_agentx_point
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py` modified +3/-7
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/perf/mi35x/test_muse_spark_agentx_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57304 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3-Flash GB300 megakernel, MiniMax-M3.1-Flash GB300 Dynamo, Qwen3.8 B200 Dynamo agg)

- 链接: https://github.com/sgl-project/sglang/pull/57304
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；关联提交 `ddaf8161086f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2442/-1012，可读 patch 5107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +29/-20 (49 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +29/-20 (49 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` modified +29/-20
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
