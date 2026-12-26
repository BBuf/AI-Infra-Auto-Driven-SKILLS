# SGLang MiniMax M2/M3 Series 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cards/providers/minimax.svg` | 未匹配到收录的 PR |
| `docs/cookbook/autoregressive/MiniMax/MiniMax-M2.5.mdx` | [#40120](https://github.com/sgl-project/sglang/pull/40120) |
| `docs/cookbook/autoregressive/MiniMax/MiniMax-M2.7.mdx` | 未匹配到收录的 PR |
| `docs/cookbook/autoregressive/MiniMax/MiniMax-M2.mdx` | 未匹配到收录的 PR |
| `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` | [#45924](https://github.com/sgl-project/sglang/pull/45924), [#46506](https://github.com/sgl-project/sglang/pull/46506), [#46546](https://github.com/sgl-project/sglang/pull/46546), [#47633](https://github.com/sgl-project/sglang/pull/47633), [#47844](https://github.com/sgl-project/sglang/pull/47844), [#55451](https://github.com/sgl-project/sglang/pull/55451), [#58369](https://github.com/sgl-project/sglang/pull/58369) |
| `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` | [#31446](https://github.com/sgl-project/sglang/pull/31446), [#45924](https://github.com/sgl-project/sglang/pull/45924), [#47187](https://github.com/sgl-project/sglang/pull/47187), [#53336](https://github.com/sgl-project/sglang/pull/53336), [#56718](https://github.com/sgl-project/sglang/pull/56718) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/minimax_m2_5.mdx` | 未匹配到收录的 PR |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/minimax_m2_5.mdx` | 未匹配到收录的 PR |
| `docs/scripts/tests/minimax-m25-deployment.test.mjs` | [#40120](https://github.com/sgl-project/sglang/pull/40120) |
| `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` | [#46506](https://github.com/sgl-project/sglang/pull/46506), [#46547](https://github.com/sgl-project/sglang/pull/46547), [#47303](https://github.com/sgl-project/sglang/pull/47303), [#47623](https://github.com/sgl-project/sglang/pull/47623), [#47699](https://github.com/sgl-project/sglang/pull/47699), [#47791](https://github.com/sgl-project/sglang/pull/47791), [#48070](https://github.com/sgl-project/sglang/pull/48070), [#57304](https://github.com/sgl-project/sglang/pull/57304) |
| `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` | [#49552](https://github.com/sgl-project/sglang/pull/49552), [#49707](https://github.com/sgl-project/sglang/pull/49707), [#53105](https://github.com/sgl-project/sglang/pull/53105) |
| `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx` | [#46052](https://github.com/sgl-project/sglang/pull/46052), [#60346](https://github.com/sgl-project/sglang/pull/60346) |
| `docs/src/snippets/configs/MiniMaxAI/minimax-m2.jsx` | 未匹配到收录的 PR |
| `docs/src/snippets/configs/MiniMaxAI/minimax-m25.jsx` | 未匹配到收录的 PR |
| `docs/src/snippets/configs/MiniMaxAI/minimax-m27.jsx` | 未匹配到收录的 PR |
| `docs/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` | [#47187](https://github.com/sgl-project/sglang/pull/47187) |
| `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` | [#45924](https://github.com/sgl-project/sglang/pull/45924), [#46546](https://github.com/sgl-project/sglang/pull/46546), [#47844](https://github.com/sgl-project/sglang/pull/47844), [#58369](https://github.com/sgl-project/sglang/pull/58369) |
| `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` | [#47187](https://github.com/sgl-project/sglang/pull/47187), [#56718](https://github.com/sgl-project/sglang/pull/56718) |
| `python/sglang/cli/_commands/MiniMaxAI--MiniMax-M3-MXFP8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/MiniMaxAI--MiniMax-M3.1-Flash.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/MiniMaxAI--MiniMax-M3.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/amd--MiniMax-M3.1-Flash-Quark-MXFP4.json` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/minimax/fused_gemma_qknorm_rope.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/minimax/fused_store_kv_index.cuh` | [#46135](https://github.com/sgl-project/sglang/pull/46135) |
| `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` | [#30971](https://github.com/sgl-project/sglang/pull/30971), [#36560](https://github.com/sgl-project/sglang/pull/36560), [#38615](https://github.com/sgl-project/sglang/pull/38615), [#45174](https://github.com/sgl-project/sglang/pull/45174), [#54733](https://github.com/sgl-project/sglang/pull/54733) |
| `python/sglang/kernels/jit/csrc/minimax/msa_v1/attn/dequant.cuh` | [#55095](https://github.com/sgl-project/sglang/pull/55095) |
| `python/sglang/kernels/jit/csrc/minimax/nvfp4_store_kv_index.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/jit/csrc/minimax/per_token_quant_ue8m0.cuh` | 未匹配到收录的 PR |
| `python/sglang/kernels/ops/activation/minimax_m3_swiglu.py` | 未匹配到收录的 PR |
| `python/sglang/kernels/ops/attention/minimax_decode_topk.py` | [#30971](https://github.com/sgl-project/sglang/pull/30971), [#36560](https://github.com/sgl-project/sglang/pull/36560), [#38615](https://github.com/sgl-project/sglang/pull/38615), [#54733](https://github.com/sgl-project/sglang/pull/54733) |
| `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` | [#36549](https://github.com/sgl-project/sglang/pull/36549), [#46690](https://github.com/sgl-project/sglang/pull/46690), [#54200](https://github.com/sgl-project/sglang/pull/54200) |
| `python/sglang/kernels/ops/attention/minimax_qknorm_rope.py` | 未匹配到收录的 PR |
| `python/sglang/kernels/ops/attention/minimax_sparse/__init__.py` | [#30793](https://github.com/sgl-project/sglang/pull/30793) |
| `python/sglang/kernels/ops/attention/minimax_sparse/common/index.py` | [#30793](https://github.com/sgl-project/sglang/pull/30793) |
| `python/sglang/kernels/ops/attention/minimax_sparse/common/nvfp4.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/common/nvfp4_gfx950.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/common/out_quant_gfx950.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/common/tile_ptr.py` | [#46135](https://github.com/sgl-project/sglang/pull/46135) |
| `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py` | [#30793](https://github.com/sgl-project/sglang/pull/30793), [#30971](https://github.com/sgl-project/sglang/pull/30971), [#46397](https://github.com/sgl-project/sglang/pull/46397), [#46786](https://github.com/sgl-project/sglang/pull/46786) |
| `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` | [#30793](https://github.com/sgl-project/sglang/pull/30793), [#30971](https://github.com/sgl-project/sglang/pull/30971), [#36527](https://github.com/sgl-project/sglang/pull/36527), [#36560](https://github.com/sgl-project/sglang/pull/36560), [#38615](https://github.com/sgl-project/sglang/pull/38615), [#42772](https://github.com/sgl-project/sglang/pull/42772), [#46135](https://github.com/sgl-project/sglang/pull/46135), [#46397](https://github.com/sgl-project/sglang/pull/46397), [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py` | [#41488](https://github.com/sgl-project/sglang/pull/41488), [#42614](https://github.com/sgl-project/sglang/pull/42614) |
| `python/sglang/kernels/ops/attention/minimax_sparse/decode/nvfp4_decode_gfx950.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` | [#30793](https://github.com/sgl-project/sglang/pull/30793), [#30971](https://github.com/sgl-project/sglang/pull/30971), [#31446](https://github.com/sgl-project/sglang/pull/31446), [#38841](https://github.com/sgl-project/sglang/pull/38841), [#46135](https://github.com/sgl-project/sglang/pull/46135), [#46397](https://github.com/sgl-project/sglang/pull/46397), [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/decode/verify_topk_gfx950.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690), [#46694](https://github.com/sgl-project/sglang/pull/46694) |
| `python/sglang/kernels/ops/attention/minimax_sparse/decode/verify_topk_idx.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py` | [#55234](https://github.com/sgl-project/sglang/pull/55234), [#55236](https://github.com/sgl-project/sglang/pull/55236) |
| `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py` | [#30793](https://github.com/sgl-project/sglang/pull/30793), [#30971](https://github.com/sgl-project/sglang/pull/30971), [#36546](https://github.com/sgl-project/sglang/pull/36546), [#46135](https://github.com/sgl-project/sglang/pull/46135), [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/prefill/gluon_prefill.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690), [#46786](https://github.com/sgl-project/sglang/pull/46786) |
| `python/sglang/kernels/ops/attention/minimax_sparse/prefill/gluon_prefill_pair_gfx950.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/prefill/index_topk_gfx950.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/prefill/nvfp4_prefill.py` | [#46690](https://github.com/sgl-project/sglang/pull/46690) |
| `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py` | [#30793](https://github.com/sgl-project/sglang/pull/30793), [#30971](https://github.com/sgl-project/sglang/pull/30971), [#31446](https://github.com/sgl-project/sglang/pull/31446), [#36546](https://github.com/sgl-project/sglang/pull/36546), [#46135](https://github.com/sgl-project/sglang/pull/46135) |
| `python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py` | [#55234](https://github.com/sgl-project/sglang/pull/55234), [#55236](https://github.com/sgl-project/sglang/pull/55236) |
| `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py` | [#48531](https://github.com/sgl-project/sglang/pull/48531) |
| `python/sglang/kernels/ops/kvcache/minimax_store_kv_index.py` | [#46135](https://github.com/sgl-project/sglang/pull/46135) |
| `python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py` | [#46691](https://github.com/sgl-project/sglang/pull/46691), [#46693](https://github.com/sgl-project/sglang/pull/46693) |
| `python/sglang/kernels/ops/moe/minimax_quant_ue8m0.py` | 未匹配到收录的 PR |
| `python/sglang/srt/arg_groups/model_overrides/minimax_m2.py` | 未匹配到收录的 PR |
| `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` | [#45925](https://github.com/sgl-project/sglang/pull/45925), [#46693](https://github.com/sgl-project/sglang/pull/46693), [#46868](https://github.com/sgl-project/sglang/pull/46868), [#47633](https://github.com/sgl-project/sglang/pull/47633), [#50338](https://github.com/sgl-project/sglang/pull/50338) |
| `python/sglang/srt/arg_groups/model_overrides/minimax_m3_hip.py` | [#46693](https://github.com/sgl-project/sglang/pull/46693), [#56400](https://github.com/sgl-project/sglang/pull/56400) |
| `python/sglang/srt/configs/minimax_vl.py` | [#28715](https://github.com/sgl-project/sglang/pull/28715), [#46140](https://github.com/sgl-project/sglang/pull/46140) |
| `python/sglang/srt/disaggregation/minimax.py` | [#45925](https://github.com/sgl-project/sglang/pull/45925) |
| `python/sglang/srt/function_call/minimax_m2.py` | [#12129](https://github.com/sgl-project/sglang/pull/12129), [#15538](https://github.com/sgl-project/sglang/pull/15538), [#36691](https://github.com/sgl-project/sglang/pull/36691) |
| `python/sglang/srt/function_call/minimax_m3.py` | [#28715](https://github.com/sgl-project/sglang/pull/28715), [#46133](https://github.com/sgl-project/sglang/pull/46133) |
| `python/sglang/srt/hardware_backend/npu/modules/minimax_m3_processor.py` | [#32941](https://github.com/sgl-project/sglang/pull/32941) |
| `python/sglang/srt/layers/attention/minimax_sparse/__init__.py` | [#52870](https://github.com/sgl-project/sglang/pull/52870) |
| `python/sglang/srt/layers/attention/minimax_sparse/base.py` | [#52870](https://github.com/sgl-project/sglang/pull/52870), [#55242](https://github.com/sgl-project/sglang/pull/55242) |
| `python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py` | [#52870](https://github.com/sgl-project/sglang/pull/52870), [#55242](https://github.com/sgl-project/sglang/pull/55242) |
| `python/sglang/srt/layers/attention/minimax_sparse/hybrid_backend.py` | [#52870](https://github.com/sgl-project/sglang/pull/52870) |
| `python/sglang/srt/layers/attention/minimax_sparse/metadata.py` | [#52870](https://github.com/sgl-project/sglang/pull/52870) |
| `python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py` | [#52870](https://github.com/sgl-project/sglang/pull/52870), [#53491](https://github.com/sgl-project/sglang/pull/53491), [#55095](https://github.com/sgl-project/sglang/pull/55095) |
| `python/sglang/srt/layers/attention/minimax_sparse/npu_backend.py` | [#52870](https://github.com/sgl-project/sglang/pull/52870) |
| `python/sglang/srt/layers/attention/minimax_sparse/rocm_backend.py` | [#52870](https://github.com/sgl-project/sglang/pull/52870) |
| `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` | [#41488](https://github.com/sgl-project/sglang/pull/41488), [#42614](https://github.com/sgl-project/sglang/pull/42614), [#46597](https://github.com/sgl-project/sglang/pull/46597), [#46694](https://github.com/sgl-project/sglang/pull/46694), [#49088](https://github.com/sgl-project/sglang/pull/49088) |
| `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` | [#28712](https://github.com/sgl-project/sglang/pull/28712), [#29250](https://github.com/sgl-project/sglang/pull/29250), [#30793](https://github.com/sgl-project/sglang/pull/30793), [#30971](https://github.com/sgl-project/sglang/pull/30971), [#31446](https://github.com/sgl-project/sglang/pull/31446), [#36527](https://github.com/sgl-project/sglang/pull/36527), [#36546](https://github.com/sgl-project/sglang/pull/36546), [#38841](https://github.com/sgl-project/sglang/pull/38841), [#41488](https://github.com/sgl-project/sglang/pull/41488), [#42614](https://github.com/sgl-project/sglang/pull/42614), [#46690](https://github.com/sgl-project/sglang/pull/46690), [#46693](https://github.com/sgl-project/sglang/pull/46693), ... (14 total) |
| `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` | [#28712](https://github.com/sgl-project/sglang/pull/28712), [#29250](https://github.com/sgl-project/sglang/pull/29250), [#30971](https://github.com/sgl-project/sglang/pull/30971) |
| `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py` | [#53219](https://github.com/sgl-project/sglang/pull/53219), [#55095](https://github.com/sgl-project/sglang/pull/55095) |
| `python/sglang/srt/layers/attention/minimax_sparse_ops/sm90_sparse_attn.py` | [#55242](https://github.com/sgl-project/sglang/pull/55242) |
| `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/minimax_m3_gfx950_mxfp8_compact_moe.json` | [#28712](https://github.com/sgl-project/sglang/pull/28712) |
| `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py` | [#46140](https://github.com/sgl-project/sglang/pull/46140), [#46693](https://github.com/sgl-project/sglang/pull/46693), [#47633](https://github.com/sgl-project/sglang/pull/47633) |
| ... | 97 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 130
- 原文档显式引用补充 PR 数: 40
- 当前文档总 PR 数: 170
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2025-10-26 | [#12129](https://github.com/sgl-project/sglang/pull/12129) | merged | Support MiniMax M2 model | `python/sglang/srt/models/minimax_m2.py`, `python/sglang/srt/function_call/minimax_m2.py` |
| 2025-10-27 | [#12186](https://github.com/sgl-project/sglang/pull/12186) | merged | improve mimax-m2 rmsnorm precision | `python/sglang/srt/models/minimax_m2.py` |
| 2025-11-08 | [#12798](https://github.com/sgl-project/sglang/pull/12798) | merged | Support capturing aux_hidden_states for minimax m2. | `python/sglang/srt/models/minimax_m2.py` |
| 2025-11-15 | [#13297](https://github.com/sgl-project/sglang/pull/13297) | merged | Fix: add missing get_embed_and_head in MiniMax M2 for Eagle3 | `python/sglang/srt/models/minimax_m2.py` |
| 2025-11-20 | [#13659](https://github.com/sgl-project/sglang/pull/13659) | merged | Super tiny remove unused MiniMaxM2MLP class | `python/sglang/srt/models/minimax_m2.py` |
| 2025-11-26 | [#13892](https://github.com/sgl-project/sglang/pull/13892) | merged | fix: correct usage of minimax-m2 deepep moe forward | `python/sglang/srt/models/minimax_m2.py` |
| 2025-12-02 | [#14047](https://github.com/sgl-project/sglang/pull/14047) | merged | Optimize topk sigmoid in minimax_m2 | `python/sglang/srt/models/minimax_m2.py` |
| 2025-12-23 | [#15538](https://github.com/sgl-project/sglang/pull/15538) | merged | Update MiniMax-M2 ToolCall and add MiniMax-M2.1 in Docs | `python/sglang/srt/function_call/minimax_m2.py` |
| 2025-12-30 | [#14416](https://github.com/sgl-project/sglang/pull/14416) | merged | Fusing RMSNormTP in minimax_m2 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-02-01 | [#16483](https://github.com/sgl-project/sglang/pull/16483) | merged | Optimizing all_reduce in RMSNormTP in minimax_m2 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-02-05 | [#18217](https://github.com/sgl-project/sglang/pull/18217) | merged | [piecewise graph]: support MiniMax-M2 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-02-27 | [#19443](https://github.com/sgl-project/sglang/pull/19443) | merged | [AMD] [MiniMax-M2.5 Day 0] Add MiniMax-M2.5 nightly accuracy test | `test/registered/amd/accuracy/mi35x/test_minimax_m25_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_minimax_m25_eval_amd.py` |
| 2026-03-02 | [#19577](https://github.com/sgl-project/sglang/pull/19577) | merged | [Feat] add PP Support for minimax-m2 series | `python/sglang/srt/models/minimax_m2.py` |
| 2026-03-07 | [#20083](https://github.com/sgl-project/sglang/pull/20083) | merged | [Nightly] Replace MiniMax-M2 with MiniMax-M2.5 | `test/registered/8-gpu-models/test_minimax_m25.py` |
| 2026-03-18 | [#19995](https://github.com/sgl-project/sglang/pull/19995) | merged | Add packed_modules_mapping for MiniMax-M2 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-03-18 | [#20870](https://github.com/sgl-project/sglang/pull/20870) | merged | [MiniMax M2] Fix KV cache scale loading | `python/sglang/srt/models/minimax_m2.py` |
| 2026-03-20 | [#20931](https://github.com/sgl-project/sglang/pull/20931) | merged | [Bugifx] qwen3 rope parameter compatibility | `python/sglang/srt/models/qwen3_moe.py` |
| 2026-03-23 | [#17695](https://github.com/sgl-project/sglang/pull/17695) | merged | [NPU] enhance accuracy for model minimaxm2 from 16.5% to 95.5% | `test/registered/ascend/llm_models/test_ascend_minimax_m2.py`, `python/sglang/srt/hardware_backend/npu/moe/topk.py`, `python/sglang/test/ascend/test_ascend_utils.py` |
| 2026-03-24 | [#20905](https://github.com/sgl-project/sglang/pull/20905) | merged | [NPU][ModelSlim] adapt w2 quant layer for Minimax2.5 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-03-31 | [#21241](https://github.com/sgl-project/sglang/pull/21241) | merged | [bugfix] Fix rope theta config for MiniMax after transformers v5 update | `python/sglang/srt/models/minimax_m2.py` |
| 2026-04-03 | [#19652](https://github.com/sgl-project/sglang/pull/19652) | merged | [Feature] NVFP4 Marlin fallback for non-Blackwell GPUs (SM75+) | `python/sglang/srt/layers/quantization/marlin_utils_fp4.py`, `python/sglang/srt/layers/quantization/modelopt_quant.py`, `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py` |
| 2026-04-03 | [#21524](https://github.com/sgl-project/sglang/pull/21524) | merged | [AMD] Add MiniMax-M2.5 nightly perf benchmarks for MI30x and MI35x | `test/registered/amd/perf/mi35x/test_minimax_m25_perf_mi35x.py`, `test/registered/amd/perf/mi30x/test_minimax_m25_perf_amd.py` |
| 2026-04-06 | [#21792](https://github.com/sgl-project/sglang/pull/21792) | merged | [CI] Add basic unit test for Minimax-M2.5 | `test/registered/8-gpu-models/test_minimax_m25_basic.py` |
| 2026-04-07 | [#20919](https://github.com/sgl-project/sglang/pull/20919) | merged | [NPU] Support dp-attention for MiniMax2.5 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-04-10 | [#20067](https://github.com/sgl-project/sglang/pull/20067) | merged | MiniMax-M2.5 - Support dp attention, dp reduce scatter, FP4 all gather, AR fusion in prepare_attn | `python/sglang/srt/models/minimax_m2.py`, `test/registered/8-gpu-models/test_minimax_m25.py` |
| 2026-04-10 | [#20967](https://github.com/sgl-project/sglang/pull/20967) | merged | 【BugFix】fix the bug of minimax_m2.5 model that causes repeated outputs when using tp16 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-04-13 | [#20673](https://github.com/sgl-project/sglang/pull/20673) | merged | [Feature][JIT Kernel] Fused TP QK norm For Minimax | `python/sglang/srt/models/minimax_m2.py` |
| 2026-04-14 | [#22722](https://github.com/sgl-project/sglang/pull/22722) | merged | [AMD] Add MiniMax-M2.7 accuracy and performance nightly tests | `python/sglang/srt/models/minimax_m2.py`, `test/registered/amd/accuracy/mi35x/test_minimax_m27_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py` |
| 2026-04-27 | [#22432](https://github.com/sgl-project/sglang/pull/22432) | closed | [NPU] add split_qkv_tp_rmsnorm_rope ops for minimax2 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-04-30 | [#23190](https://github.com/sgl-project/sglang/pull/23190) | merged | [NPU] add split_qkv_tp_rmsnorm_rope ops for minimax2 & fix eagle3 hidden states capture in dp attn mode | `python/sglang/srt/models/minimax_m2.py` |
| 2026-05-14 | [#25197](https://github.com/sgl-project/sglang/pull/25197) | merged | ci: decouple stage and runner for cuda registry | `test/registered/layers/test_fla_layernorm_guard.py`, `test/registered/models/test_dummy_grok_models.py`, `test/registered/models/test_ministral3_models.py` |
| 2026-05-14 | [#25236](https://github.com/sgl-project/sglang/pull/25236) | merged | ci: H200 conditional split + dsv4 est_time recalibration (h200 partition 6→2) | `test/registered/8-gpu-models/test_deepseek_v32_indexcache.py`, `test/registered/8-gpu-models/test_deepseek_v3_mtp.py`, `test/registered/8-gpu-models/test_dsa_models_mtp.py` |
| 2026-05-16 | [#25420](https://github.com/sgl-project/sglang/pull/25420) | merged | [CI] Rename basic CI `stage-a/b/c` -> `base-a/b/c` for symmetry with extra CI | `.github/workflows/pr-test-multimodal-gen.yml`, `test/registered/bench_fn/test_bench_serving_reasoning_stream.py`, `test/registered/function_call/test_kimik2_detector.py` |
| 2026-05-18 | [#25684](https://github.com/sgl-project/sglang/pull/25684) | merged | [CI] Enable weight prefetch for 8-gpu-h200 basic tests | `test/registered/8-gpu-models/test_minimax_m25_basic.py`, `test/registered/radix_cache/test_unified_radix_cache_kl_hicache.py` |
| 2026-05-28 | [#25061](https://github.com/sgl-project/sglang/pull/25061) | merged | Fix MiniMax-M2.7 on CPU | `python/sglang/srt/models/minimax_m2.py` |
| 2026-05-28 | [#26610](https://github.com/sgl-project/sglang/pull/26610) | merged | test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit) | `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`, `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py` |
| 2026-05-29 | [#26673](https://github.com/sgl-project/sglang/pull/26673) | merged | [refactor] remove unused op_mlp | `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/models/glm4_moe_lite.py` |
| 2026-06-01 | [#26714](https://github.com/sgl-project/sglang/pull/26714) | merged | fix test cases failed in nightly pipeline | `python/sglang/srt/entrypoints/engine.py`, `test/registered/ascend/llm_models/test_ascend_minimax_m2.py` |
| 2026-06-02 | [#25813](https://github.com/sgl-project/sglang/pull/25813) | merged | docs(cookbook): port popular model usage guides into cookbook pages | `docs_new/docs/basic_usage/deepseek_v32.mdx`, `docs_new/docs/basic_usage/deepseek_v3.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` |
| 2026-06-03 | [#27001](https://github.com/sgl-project/sglang/pull/27001) | merged | [AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests | `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` |
| 2026-06-04 | [#27126](https://github.com/sgl-project/sglang/pull/27126) | merged | [AMD] Add MiniMax-M2.5 TP=4 nightly accuracy test for MI355X | `test/registered/amd/accuracy/mi35x/test_minimax_m25_tp4_eval_mi35x.py` |
| 2026-06-06 | [#27248](https://github.com/sgl-project/sglang/pull/27248) | merged | [Doc][CPU]Update Cookbook with Xeon support info | `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx` |
| 2026-06-07 | [#22300](https://github.com/sgl-project/sglang/pull/22300) | merged | [NVIDIA] Fix FP8 gemm performance with fp16 models (MInimax-M2.5) | `python/sglang/srt/layers/quantization/fp8_utils.py`, `python/sglang/srt/layers/quantization/fp8.py`, `python/sglang/srt/model_loader/utils.py` |
| 2026-06-09 | [#19468](https://github.com/sgl-project/sglang/pull/19468) | closed | fix[minimax]: support deepep with minimax models | `python/sglang/srt/server_args.py`, `docker/Dockerfile`, `scripts/ci/cuda/ci_install_deepep.sh` |
| 2026-06-10 | [#23906](https://github.com/sgl-project/sglang/pull/23906) | merged | [Refactor] Cuda Graph Runner/Backend Refactor | `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` |
| 2026-06-11 | [#24465](https://github.com/sgl-project/sglang/pull/24465) | merged | [NVIDIA] Update Minimax-M2.5,M2.7 docs with flags for performance | `docs_new/src/snippets/autoregressive/minimax-m27-deployment.jsx`, `docs_new/src/snippets/autoregressive/minimax-m25-deployment.jsx`, `docs_new/docs/references/environment_variables.mdx` |
| 2026-06-11 | [#17826](https://github.com/sgl-project/sglang/pull/17826) | closed | Support Pipeline and Data Parallelism for MiniMax-M2 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-06-12 | [#28060](https://github.com/sgl-project/sglang/pull/28060) | merged | docs | `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` |
| 2026-06-12 | [#28062](https://github.com/sgl-project/sglang/pull/28062) | merged | docs(minimax-m3): warm-steady-state benchmark numbers | `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` |
| 2026-06-13 | [#28150](https://github.com/sgl-project/sglang/pull/28150) | merged | docs(minimax-m3): add high-concurrency throughput tip for H200 bf16 | `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` |
| 2026-06-15 | [#28207](https://github.com/sgl-project/sglang/pull/28207) | merged | docs(minimax-m3): refresh B200 benchmarks (tp8, piecewise) + add GPQA | `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py` |
| 2026-06-18 | [#28668](https://github.com/sgl-project/sglang/pull/28668) | merged | docs(minimax-m3): add MMMU-Pro accuracy to B200 benchmark card | `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` |
| 2026-06-18 | [#20489](https://github.com/sgl-project/sglang/pull/20489) | closed | fix(dp-attn): fix issues with dp-attention for MiniMax M2 and general… | `python/sglang/srt/models/minimax_m2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/layers/rotary_embedding/base.py` |
| 2026-06-18 | [#20975](https://github.com/sgl-project/sglang/pull/20975) | closed | fix(dp-attn): fix issues with dp-attention for MiniMax M2 | `python/sglang/srt/models/minimax_m2.py`, `python/sglang/srt/layers/dp_attention.py`, `python/sglang/srt/model_executor/model_runner.py` |
| 2026-06-18 | [#20873](https://github.com/sgl-project/sglang/pull/20873) | closed | docs: add MiniMax-M2.7 and M2.7-highspeed model support | `docs/basic_usage/minimax_m2.md`, `docs/supported_models/text_generation/generative_models.md` |
| 2026-06-19 | [#28697](https://github.com/sgl-project/sglang/pull/28697) | merged | [docs] Add B300 cookbook deployment options | `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` |
| 2026-06-22 | [#28712](https://github.com/sgl-project/sglang/pull/28712) | merged | [minimax-m3] Split 1/4: sparse attention ops + JIT kernels + config foundation | `python/sglang/srt/layers/attention/minimax_sparse_ops/decode/flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/prefill/flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py` |
| 2026-06-23 | [#22744](https://github.com/sgl-project/sglang/pull/22744) | merged | [NVIDIA] Support TF32 matmul to improve MiniMax gate gemm performance | `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/server_args.py`, `docs_new/docs/advanced_features/server_arguments.mdx` |
| 2026-06-23 | [#28777](https://github.com/sgl-project/sglang/pull/28777) | merged | docs(minimax-m3): use published AMD ROCm images | `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` |
| 2026-06-26 | [#29250](https://github.com/sgl-project/sglang/pull/29250) | merged | Fix MiniMax MSA fallback when fmha plan is unavailable | `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` |
| 2026-06-27 | [#28713](https://github.com/sgl-project/sglang/pull/28713) | merged | [minimax-m3] Split 2/4: mem-cache / HiCache / sparse KV pool | `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py`, `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py`, `python/sglang/srt/model_executor/pool_configurator.py` |
| 2026-06-28 | [#28714](https://github.com/sgl-project/sglang/pull/28714) | merged | [minimax-m3] Split 3/4: disagg K-only index-K transfer | `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py`, `python/sglang/srt/disaggregation/mooncake/conn.py`, `python/sglang/srt/disaggregation/nixl/conn.py` |
| 2026-07-11 | [#28715](https://github.com/sgl-project/sglang/pull/28715) | merged | [minimax-m3] Split 4/4: model + VL + glue + function-call + fp8 quant + generic infra | `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_vl_common.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py` |
| 2026-07-15 | [#30793](https://github.com/sgl-project/sglang/pull/30793) | merged | [Kernel] Migrate linear-attention, MiniMax-sparse and diffusion kernels to sglang.kernels (RFC #29630, Phase 2.5, 6/7) | `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py` |
| 2026-07-20 | [#31819](https://github.com/sgl-project/sglang/pull/31819) | merged | docs(cookbook): revert MiniMax-M3 to dev image (model not yet in a release) | `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` |
| 2026-07-26 | [#30613](https://github.com/sgl-project/sglang/pull/30613) | merged | [AMD] Nightly Test Coverage - Minimax-M3-MXFP8 Accuracy Test | `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py` |
| 2026-07-30 | [#31989](https://github.com/sgl-project/sglang/pull/31989) | merged | feat: Support nvidia/MiniMax-M3-NVFP4 | `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py` |
| 2026-08-01 | [#30971](https://github.com/sgl-project/sglang/pull/30971) | merged | [minimax-m3] fp8 attention GEMMs on SM100 (fp8_e4m3 KV + trtllm_mha) | `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_fp8_attn_gemm.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_msa_fp8_parity.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` |
| 2026-08-04 | [#33402](https://github.com/sgl-project/sglang/pull/33402) | merged | [AMD] Enable block-fp8 + quick INT4 all-reduce in MiniMax-M3 MI35x nightly Test | `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py` |
| 2026-08-10 | [#33962](https://github.com/sgl-project/sglang/pull/33962) | merged | enable TRT-LLM for MiniMax M3 by preserving SwiGLU params | `python/sglang/srt/models/minimax_m3.py` |
| 2026-08-13 | [#31956](https://github.com/sgl-project/sglang/pull/31956) | merged | Optimize MiniMax-M2.7 on CPU | `python/sglang/srt/models/minimax_m2.py` |
| 2026-08-13 | [#32941](https://github.com/sgl-project/sglang/pull/32941) | merged | [minimax m3][npu]Adaptation of Minimax M3(w8a8) for NPU platforms [1/2] | `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py` |
| 2026-08-14 | [#34542](https://github.com/sgl-project/sglang/pull/34542) | merged | [MiniMax-M3] Overlap shared and routed experts | `python/sglang/srt/models/minimax_m3.py` |
| 2026-08-18 | [#32099](https://github.com/sgl-project/sglang/pull/32099) | merged | [AMD] MiniMax-M3 : Fuse QKV+index proj for block-fp8 | `python/sglang/srt/models/minimax_m3.py` |
| 2026-08-20 | [#18310](https://github.com/sgl-project/sglang/pull/18310) | closed | [Fix] MiniMax-M2.1 CUDA Graph + torch.compile crashes due to outplace_all_reduce being traced by Dynamo | `python/sglang/srt/distributed/parallel_state.py` |
| 2026-08-25 | [#36142](https://github.com/sgl-project/sglang/pull/36142) | merged | [AMD][CI] Add MiniMax-M3-MXFP8 MI35x nightly perf benchmark | `test/registered/amd/perf/mi35x/test_minimax_m3_perf_mi35x.py` |
| 2026-08-25 | [#20031](https://github.com/sgl-project/sglang/pull/20031) | closed | fix(minimax): support loading merged expert weights (w13) for awq | `tests/registered/models/test_minimax_m2_weights.py`, `python/sglang/srt/models/minimax_m2.py` |
| 2026-08-28 | [#35290](https://github.com/sgl-project/sglang/pull/35290) | merged | [XPU] Lazily import tvm_ffi-dependent all_reduce kernel in minimax_m2 | `python/sglang/srt/models/minimax_m2.py` |
| 2026-08-29 | [#22934](https://github.com/sgl-project/sglang/pull/22934) | closed | Minimax eplb bugfix | `python/sglang/srt/models/minimax_m2.py` |
| 2026-08-29 | [#23301](https://github.com/sgl-project/sglang/pull/23301) | closed | [sgl] Stream MiniMax M2 string parameters token-by-token | `python/sglang/srt/function_call/minimax_m2.py` |
| 2026-09-08 | [#36527](https://github.com/sgl-project/sglang/pull/36527) | merged | MiniMax-M3: share the sparse index top-k across layers and reuse the decode top-k buffer | `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` |
| 2026-09-08 | [#36557](https://github.com/sgl-project/sglang/pull/36557) | merged | MiniMax-M3: Triton split-K router GEMV with in-kernel fixup | `python/sglang/srt/models/minimax_m3.py` |
| 2026-09-12 | [#37254](https://github.com/sgl-project/sglang/pull/37254) | merged | [AMD] Fix Quark load of MiniMax-M3 MXFP4 index_qkv_proj | `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py` |
| 2026-09-17 | [#36576](https://github.com/sgl-project/sglang/pull/36576) | merged | MiniMax-M3: allow shared-experts fusion on ROCm gfx942 and newer | `python/sglang/srt/models/minimax_m3_vl.py`, `python/sglang/srt/models/minimax_m3.py` |
| 2026-09-22 | [#31446](https://github.com/sgl-project/sglang/pull/31446) | merged | [HiSparse] Add MHA hisparse support for MiniMax M3 | `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py` |
| 2026-09-23 | [#36546](https://github.com/sgl-project/sglang/pull/36546) | merged | MiniMax-M3: run the sparse prefill main attention through AITER Gluon paged attention | `python/sglang/srt/layers/attention/minimax_sparse_ops/gluon_prefill.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py` |
| 2026-09-23 | [#36560](https://github.com/sgl-project/sglang/pull/36560) | merged | MiniMax-M3: wave64 histogram-select decode top-k, and raise kMaxNumBlocks for CUDA graphs | `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh`, `python/sglang/kernels/ops/attention/minimax_decode_topk.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` |
| 2026-09-24 | [#36549](https://github.com/sgl-project/sglang/pull/36549) | merged | MiniMax-M3: allocate the lightning-indexer K cache in fp8 on gfx95 | `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` |
| 2026-09-25 | [#41198](https://github.com/sgl-project/sglang/pull/41198) | merged | [Refactor] Move Step-3.5, GLM5-Next, Dots3, MiniMax-M3 and Qwen3.5 onto ffn_exit | `python/sglang/srt/models/minimax_m3.py` |
| 2026-10-01 | [#41497](https://github.com/sgl-project/sglang/pull/41497) | merged | [AMD] Fix MiniMax-M3 EAGLE3 verification on ROCm | `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `test/registered/amd/test_minimax_rocm_verify.py` |
| 2026-10-02 | [#41488](https://github.com/sgl-project/sglang/pull/41488) | merged | [AMD] Add opt-in MiniMax-M3 TP4 indexer context partitioning | `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` |
| 2026-10-04 | [#35357](https://github.com/sgl-project/sglang/pull/35357) | merged | [AMD] MiniMax-M3: fuse sparse QK norm, RoPE and cache writes with AITER | `python/sglang/srt/models/minimax_m3.py` |
| 2026-10-04 | [#41707](https://github.com/sgl-project/sglang/pull/41707) | merged | [AMD] Use AITER ASM prefill for MiniMax-M3 HD128 attention | `test/registered/amd/test_minimax_hd128_asm_prefill.py`, `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/environ.py` |
| 2026-10-08 | [#38615](https://github.com/sgl-project/sglang/pull/38615) | merged | [MiniMax-M3] Instantiate the decode block top-k in register buckets | `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh`, `test/registered/kernels/ops/attention/test_minimax_decode_topk.py`, `test/registered/kernels/ops/attention/test_minimax_decode_topk_page_table.py` |
| 2026-10-08 | [#38841](https://github.com/sgl-project/sglang/pull/38841) | merged | [MiniMax-M3] Decode: paged K/V tile loads and a tiny GEMM for the router projection | `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `test/registered/kernels/ops/attention/test_minimax_sparse_decode_paged_tile.py` |
| 2026-10-09 | [#42772](https://github.com/sgl-project/sglang/pull/42772) | merged | [AMD] Keep MiniMax decode-score tile at 128 tokens off gfx950 | `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` |
| 2026-10-09 | [#43259](https://github.com/sgl-project/sglang/pull/43259) | merged | [AMD] Run the MiniMax indexer CP test on MI35X, not MI300 | `test/registered/amd/test_minimax_indexer_cp.py` |
| 2026-10-09 | [#42614](https://github.com/sgl-project/sglang/pull/42614) | merged | [AMD] MiniMax-M3 indexer CP: packed scoring for EAGLE verify rows | `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py` |
| 2026-10-21 | [#40120](https://github.com/sgl-project/sglang/pull/40120) | merged | [Doc] [NPU] cookbook: add tested A2 deployment and A3 reference for MiniMax-M2.5 | `docs/cookbook/autoregressive/MiniMax/MiniMax-M2.5.mdx`, `docs/src/snippets/autoregressive/minimax-m25-deployment.jsx`, `docs/scripts/tests/minimax-m25-deployment.test.mjs` |
| 2026-10-22 | [#34241](https://github.com/sgl-project/sglang/pull/34241) | merged | [Fix] [AMD] test: Recalibrate MiniMax-M2.7 GSM8K threshold 0.93->0.91 for MI300 runners | `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py` |
| 2026-10-23 | [#45924](https://github.com/sgl-project/sglang/pull/45924) | merged | [Doc] Cookbook: add MiniMax-M3.1 | `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` |
| 2026-10-24 | [#45179](https://github.com/sgl-project/sglang/pull/45179) | merged | [Perf] diffusion/minimax-h3: Batch the video VAE decoder tiles and fuse the output chain | `python/sglang/test/kernels/minimax_h3_vae.py` |
| 2026-10-24 | [#46133](https://github.com/sgl-project/sglang/pull/46133) | merged | [Fix] minimax-m3: Type nested tool-call arguments and count self-opened reasoning | `test/registered/unit/function_call/test_minimax_m3_detector.py`, `python/sglang/srt/function_call/minimax_m3.py` |
| 2026-10-25 | [#46135](https://github.com/sgl-project/sglang/pull/46135) | merged | [Perf] minimax-sparse: Speed up MiniMax-M3 sparse attention on Hopper | `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py` |
| 2026-10-25 | [#46140](https://github.com/sgl-project/sglang/pull/46140) | merged | [Feat] quantization: Add the MiniMax-M3.1 NVFP4 MoE method | `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py`, `python/sglang/srt/configs/minimax_vl.py`, `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py` |
| 2026-10-26 | [#46506](https://github.com/sgl-project/sglang/pull/46506) | merged | [Doc] cookbook: Add MiniMax-M3.1-Flash AgentX launches and refresh with nine InferenceX PRs | `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` |
| 2026-10-26 | [#46546](https://github.com/sgl-project/sglang/pull/46546) | merged | [Doc] cookbook: MiniMax-M3.1 GB200 recipes and B200 Low-Latency (MonoKernel) | `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` |
| 2026-10-26 | [#46547](https://github.com/sgl-project/sglang/pull/46547) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches with MiniMax-M3.1-Flash B200 / GB200 HiCache points | `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` |
| 2026-10-26 | [#45925](https://github.com/sgl-project/sglang/pull/45925) | merged | [Feat] minimax: Support MiniMax-M3.1-Flash | `python/sglang/srt/multimodal/processors/minimax_m3_vl.py`, `test/registered/unit/multimodal/test_minimax_m31_processor.py`, `test/registered/unit/models/test_minimax_m31_model.py` |
| 2026-10-29 | [#46868](https://github.com/sgl-project/sglang/pull/46868) | merged | [Feat] minimax-m3.1: Support DSpark on Hopper | `test/registered/unit/models/test_minimax_m31_model.py`, `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py`, `test/registered/amd/test_minimax_rocm_verify.py` |
| 2026-10-29 | [#47303](https://github.com/sgl-project/sglang/pull/47303) | merged | [Doc] cookbook: Add MiniMax-M3.1-Flash B300 TP2 SPF AgentX points | `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` |
| 2026-10-30 | [#46627](https://github.com/sgl-project/sglang/pull/46627) | merged | [Test] minimax-m3.1: Add nightly e2e tests on H200 and B300 | `test/registered/e2e/models_large/test_minimax_m31_flash_gb300.py`, `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py` |
| 2026-10-31 | [#45174](https://github.com/sgl-project/sglang/pull/45174) | merged | [Fix] Minimax-M3: Deterministic tie-breaking in the CUDA radix decode top-k | `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh`, `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` |
| 2026-10-31 | [#47623](https://github.com/sgl-project/sglang/pull/47623) | merged | [Doc] cookbook: Update MiniMax-M3.1-Flash AgentX launches | `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` |
| 2026-11-01 | [#47699](https://github.com/sgl-project/sglang/pull/47699) | merged | [Doc] cookbook: Add MiniMax-M3.1-Flash GB300 PD AgentX points | `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` |
| 2026-11-01 | [#47789](https://github.com/sgl-project/sglang/pull/47789) | merged | [CI] nightly: Disable the MiniMax-M3.1-Flash H200 test while it times out | `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py` |
| 2026-11-01 | [#46690](https://github.com/sgl-project/sglang/pull/46690) | merged | [Feat] [AMD] minimax: gfx950 sparse attention, NVFP4 KV and DSpark verify kernels | `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/nvfp4_decode_gfx950.py` |
| 2026-11-01 | [#46691](https://github.com/sgl-project/sglang/pull/46691) | merged | [Feat] [AMD] minimax: gfx950 MoE, router GEMV, block-fp8 GEMM and fp8 producer kernels | `python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py`, `test/registered/kernels/ops/layernorm/test_minimax_m3_rmsnorm.py` |
| 2026-11-02 | [#47791](https://github.com/sgl-project/sglang/pull/47791) | merged | [Doc] cookbook: Sync MiniMax-M3.1-Flash GB300 AgentX points | `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` |
| 2026-11-02 | [#47675](https://github.com/sgl-project/sglang/pull/47675) | merged | [Refactor] memory-pool: Build MiniMax K-only index host pools from buffer info | `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py`, `python/sglang/srt/mem_cache/pool_host/mha.py`, `python/sglang/srt/mem_cache/memory_pool.py` |
| 2026-11-02 | [#47844](https://github.com/sgl-project/sglang/pull/47844) | merged | [Doc] [AMD] cookbook: Verify MiniMax-M3.1-Flash High-Throughput on MI355X | `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` |
| 2026-11-03 | [#48070](https://github.com/sgl-project/sglang/pull/48070) | merged | [Doc] cookbook: Add MiniMax-M3.1-Flash GB300 MonoKernel and DEP16 AgentX points | `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` |
| 2026-11-03 | [#47119](https://github.com/sgl-project/sglang/pull/47119) | merged | [Feat] sgl-router: Render MiniMax-M3 and M3.1 through sglang-processor | `rust/sglang-processor/src/render/models/minimax_m3.rs`, `rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json`, `rust/sglang-processor/tests/fixtures/parity/minimax-m3.json` |
| 2026-11-03 | [#48125](https://github.com/sgl-project/sglang/pull/48125) | merged | [Feat] unified_cache: Support MiniMax-M3.1 in the direct external linker | `test/registered/unit/mem_cache/test_linker_pool_assembler.py`, `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py` |
| 2026-11-05 | [#47187](https://github.com/sgl-project/sglang/pull/47187) | merged | [Doc] minimax-m3: Route GB300 decode to trtllm_mha in the cookbook recipe (prefill stays fa4) | `docs/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` |
| 2026-11-06 | [#46597](https://github.com/sgl-project/sglang/pull/46597) | merged | [Perf] [NVIDIA] minimax-sparse: Run the decode indexer CP on Hopper at TP4 and TP8 | `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py`, `test/registered/kernels/ops/attention/test_minimax_indexer_cp.py` |
| 2026-11-07 | [#48531](https://github.com/sgl-project/sglang/pull/48531) | merged | [Perf] [NVIDIA] fp8: Let the Hopper block GEMV take K=6144 for MiniMax M3.1 | `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py` |
| 2026-11-08 | [#46693](https://github.com/sgl-project/sglang/pull/46693) | merged | [Feat] [AMD] minimax: Support MiniMax-M3.1-Flash on MI350X / MI355X (gfx950) | `python/sglang/srt/models/minimax_common/amd/minimax_m3_hip.py`, `test/registered/unit/models/test_minimax_m31_model.py`, `python/sglang/srt/layers/quantization/minimax_m3_nvfp4_hip.py` |
| 2026-11-08 | [#46694](https://github.com/sgl-project/sglang/pull/46694) | merged | [Perf] [AMD] minimax: decode indexer CP for DSpark verify on the NVFP4 index cache | `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `test/registered/unit/models/test_minimax_m31_model.py`, `python/sglang/srt/models/minimax_m3.py` |
| 2026-11-09 | [#49088](https://github.com/sgl-project/sglang/pull/49088) | merged | [Perf] [NVIDIA] minimax-sparse: Run the decode indexer CP on Hopper at TP8 with attention DP2 | `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` |
| 2026-11-10 | [#46052](https://github.com/sgl-project/sglang/pull/46052) | merged | [Doc] cookbook: Fix the dead MiniMax-H3 "Learn more" anchors | `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx` |
| 2026-11-10 | [#46944](https://github.com/sgl-project/sglang/pull/46944) | merged | [CI] [AMD] minimax-m3.1: Add a MI35x MXFP4 + DSpark nightly accuracy gate | `test/registered/amd/accuracy/mi35x/test_minimax_m31_flash_mxfp4_eval_mi35x.py` |
| 2026-11-10 | [#49552](https://github.com/sgl-project/sglang/pull/49552) | merged | [Feat] diffusion/model: Support MiniMaxAI/MiniMax-H3-Image | `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` |
| 2026-11-12 | [#49793](https://github.com/sgl-project/sglang/pull/49793) | merged | [CI] [NPU] accuracy: Add 8-NPU suite for MiniMax-M2.5 W8A8 4p GPQA | `test/registered/npu/accuracy/minimax_m2_5/test_npu_minimax_m2_5_w8a8_4p_in64k_out1k_prefix90_50ms_gpqa.py` |
| 2026-11-12 | [#49707](https://github.com/sgl-project/sglang/pull/49707) | merged | [Feat] [AMD] diffusion: Run MiniMax-H3-Image on ROCm and add MI300X/MI325X/MI350X/MI355X cookbook recipes | `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` |
| 2026-11-16 | [#50489](https://github.com/sgl-project/sglang/pull/50489) | merged | [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX MiniMax-M3.1-Flash DSpark curve on MI35x | `test/registered/amd/perf/mi35x/test_minimax_m31_flash_agentx_mi35x.py` |
| 2026-11-19 | [#51382](https://github.com/sgl-project/sglang/pull/51382) | merged | [Perf] MiniMax-M3: overlap the shared expert with MegaMoE under CUDA graph | `python/sglang/srt/models/minimax_m3.py` |
| 2026-11-24 | [#36691](https://github.com/sgl-project/sglang/pull/36691) | merged | [Fix] function_call: Make MiniMax-M2 streaming match detect_and_parse | `test/registered/unit/function_call/test_minimax_m2_detector.py`, `python/sglang/srt/function_call/minimax_m2.py` |
| 2026-11-26 | [#47610](https://github.com/sgl-project/sglang/pull/47610) | merged | [Fix] pd: Pair MiniMax sparse state by layer id under PP | `test/registered/unit/disaggregation/test_mooncake_transfer_batching.py`, `python/sglang/srt/mem_cache/static_kv_storage.py`, `python/sglang/srt/mem_cache/memory_pool.py` |
| 2026-11-27 | [#52870](https://github.com/sgl-project/sglang/pull/52870) | merged | [Refactor] minimax_sparse: Split MiniMax sparse attention into platform/quantization subpackage | `python/sglang/srt/layers/attention/minimax_sparse/npu_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse/base.py` |
| 2026-11-27 | [#53491](https://github.com/sgl-project/sglang/pull/53491) | merged | [Fix] minimax: Cap MSA-v1 decode plan pages at the indexer limit | `test/registered/unit/models/test_minimax_m31_model.py`, `python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py` |
| 2026-11-28 | [#46397](https://github.com/sgl-project/sglang/pull/46397) | merged | [Fix] [AMD] deterministic: Batch-invariant MiniMax sparse-attention decode | `test/registered/amd/test_minimax_sparse_decode_batch_invariant.py`, `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` |
| 2026-11-28 | [#51623](https://github.com/sgl-project/sglang/pull/51623) | merged | [Fix] minimax-m3: Give the vision tower the `device` the DP encoder reads on an empty rank | `test/registered/unit/models/test_minimax_m31_model.py`, `python/sglang/srt/models/minimax_vl_common.py` |
| 2026-12-03 | [#50338](https://github.com/sgl-project/sglang/pull/50338) | merged | [Perf] minimax_m3: Default MXFP8 dense GEMMs to prebuilt CUTLASS outside decode servers | `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` |
| 2026-12-04 | [#51596](https://github.com/sgl-project/sglang/pull/51596) | merged | [Perf] [NVIDIA] minimax-m3.1: Overlap the routed-input NVFP4 quant with the router GEMM | `test/registered/unit/models/test_minimax_m31_model.py`, `python/sglang/srt/models/minimax_m3.py` |
| 2026-12-05 | [#51606](https://github.com/sgl-project/sglang/pull/51606) | merged | [Perf] minimax-m3: Leave SMs for the shared experts forked beside MegaMoE | `python/sglang/srt/models/minimax_m3.py` |
| 2026-12-05 | [#55451](https://github.com/sgl-project/sglang/pull/55451) | merged | [Doc] cookbook: Pin MiniMax-M3.1 MSA install to the Dockerfile's MSA_COMMIT | `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` |
| 2026-12-08 | [#46786](https://github.com/sgl-project/sglang/pull/46786) | merged | [Fix] [AMD] deterministic: Use one partition in the MiniMax Gluon sparse prefill | `test/registered/unit/layers/attention/test_minimax_gluon_prefill_splits.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/gluon_prefill.py`, `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py` |
| 2026-12-08 | [#54733](https://github.com/sgl-project/sglang/pull/54733) | merged | [Perf] [NVIDIA] minimax-m3: Add an early-release instantiation of the decode radix top-k | `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh`, `python/sglang/kernels/ops/attention/minimax_decode_topk.py`, `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` |
| 2026-12-08 | [#53336](https://github.com/sgl-project/sglang/pull/53336) | merged | [Feat] minimax_m3_vl: Support `--language-model-only` | `test/registered/unit/models/test_minimax_m3_vl_language_model_only.py`, `python/sglang/srt/models/minimax_m3_vl.py`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` |
| 2026-12-08 | [#53219](https://github.com/sgl-project/sglang/pull/53219) | merged | [Fix] minimax-m3: Build the MSA-v1 page table with one 2-D gather | `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py` |
| 2026-12-08 | [#55633](https://github.com/sgl-project/sglang/pull/55633) | merged | [CI] [AMD] nightly-benchmark: Add MiniMax-M3 to the fixed-length bench on MI35x | `test/registered/amd/perf/mi35x/test_minimax_m3_mxfp8_fixed_length_bench_mi35x.py`, `test/registered/amd/perf/mi35x/test_minimax_m3_mxfp4_fixed_length_bench_mi35x.py` |
| 2026-12-09 | [#55095](https://github.com/sgl-project/sglang/pull/55095) | merged | [Fix] [NVIDIA] minimax_m3: Run MSA-v1 NVFP4 decode on SM107 (Rubin) | `test/registered/unit/layers/attention/test_minimax_msa_v1_qmul4_capability.py`, `python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py` |
| 2026-12-09 | [#55234](https://github.com/sgl-project/sglang/pull/55234) | merged | [Perf] [NVIDIA] minimax-m3: SM90 FP8-KV sparse prefill block selection kernels | `python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py`, `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py` |
| 2026-12-09 | [#56718](https://github.com/sgl-project/sglang/pull/56718) | merged | [Doc] [NPU] cookbook: add cookbook for MiniMax-M3 | `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` |
| 2026-12-11 | [#54357](https://github.com/sgl-project/sglang/pull/54357) | merged | [Perf] MiniMax-M3: Run the vision patch embedding through Conv3dLayer | `python/sglang/srt/models/minimax_vl_common.py` |
| 2026-12-11 | [#57304](https://github.com/sgl-project/sglang/pull/57304) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3-Flash GB300 megakernel, MiniMax-M3.1-Flash GB300 Dynamo, Qwen3.8 B200 Dynamo agg) | `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` |
| 2026-12-12 | [#47633](https://github.com/sgl-project/sglang/pull/47633) | merged | [Feat] minimax-m3: Serve M3.1 NVFP4 MoE with DeepEP low-latency NVFP4 dispatch and CuteDSL masked GEMM | `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py`, `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py`, `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` |
| 2026-12-13 | [#56354](https://github.com/sgl-project/sglang/pull/56354) | merged | [Perf] [NVIDIA] minimax_m3: Route and stage the NVFP4 MegaMoE inputs in one launch | `python/sglang/srt/models/minimax_m3.py` |
| 2026-12-14 | [#54194](https://github.com/sgl-project/sglang/pull/54194) | merged | [Feat] sglang-processor: Render MiniMax-M3 image chats with one placeholder per image | `rust/sglang-processor/src/render/models/minimax_m3.rs`, `rust/sglang-processor/tests/minimax_m3_images.rs`, `rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json` |
| 2026-12-14 | [#54200](https://github.com/sgl-project/sglang/pull/54200) | merged | [Fix] [AMD] minimax: Stop the qk-norm/RoPE cache kernel from compiling per batch shape | `test/registered/kernels/ops/attention/test_minimax_m3_qk_norm_rope.py`, `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` |
| 2026-12-14 | [#54128](https://github.com/sgl-project/sglang/pull/54128) | merged | [Perf] [AMD] MiniMax-M3: Run the vision tower's unquantized linear with F.linear | `python/sglang/srt/models/minimax_vl_common.py` |
| 2026-12-15 | [#56400](https://github.com/sgl-project/sglang/pull/56400) | merged | [Perf] [AMD] minimax: Keep custom all-reduce on for the M3.1 Quark export on gfx942 | `test/registered/unit/test_minimax_m3_gfx942_custom_all_reduce.py`, `python/sglang/srt/arg_groups/model_overrides/minimax_m3_hip.py` |
| 2026-12-16 | [#58369](https://github.com/sgl-project/sglang/pull/58369) | merged | [Doc] cookbook: Offer DSpark for MiniMax-M3.1-Flash on H200 | `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` |
| 2026-12-18 | [#55236](https://github.com/sgl-project/sglang/pull/55236) | merged | [Perf] [NVIDIA] minimax-m3: SM90 FP8-KV sparse prefill attention, dense paths | `python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py`, `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py` |
| 2026-12-21 | [#55746](https://github.com/sgl-project/sglang/pull/55746) | merged | [Perf] multimodal: Take MiniMax-M3 and DeepSeek-V4.1 per-image work off the tokenizer event loop | `test/registered/unit/multimodal/test_minimax_m31_processor.py`, `python/sglang/srt/multimodal/processors/minimax_m3_vl.py` |
| 2026-12-22 | [#55242](https://github.com/sgl-project/sglang/pull/55242) | merged | [Perf] [NVIDIA] minimax-m3: Serve the SM90 FP8-KV sparse prefill on its dense paths | `python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py`, `test/registered/unit/layers/attention/test_minimax_sparse_subpackage.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/sm90_sparse_attn.py` |
| 2026-12-22 | [#60346](https://github.com/sgl-project/sglang/pull/60346) | merged | [Doc] cookbook: Add v1.0.1 single-node NVIDIA BF16 scaling recipes for Wan2.2 and MiniMax-H3 | `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx` |
| 2026-12-22 | [#53105](https://github.com/sgl-project/sglang/pull/53105) | merged | [Feat] [NPU] diffusion: Enable and optimize MiniMax-H3-Image on Ascend A3 | `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` |

## 逐 PR diff 审计卡

### PR #12129 - Support MiniMax M2 model

- 链接: https://github.com/sgl-project/sglang/pull/12129
- 状态/时间: merged / 2025-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/minimax_m2.py`, `python/sglang/srt/models/minimax_m2.py`；关联提交 `7ebc28f5d657`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+1320/-1，可读 patch 1365 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Support MiniMax M2 model」；模型线: MiniMax M2/M3 Series；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/minimax_m2.py`, `python/sglang/srt/function_call/minimax_m2.py`；技术摘要: 覆盖「Support MiniMax M2 model」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`, `python/sglang/srt/function_call/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` added +922/-0 (922 lines); hunks: -0,0 +1,922; symbols: MiniMaxM2RMSNormTP, __init__, weight_loader, forward，涉及 `MiniMaxM2RMSNormTP, __init__, weight_loader`；`python/sglang/srt/function_call/minimax_m2.py` added +367/-0 (367 lines); hunks: -0,0 +1,367; symbols: _safe_val, MinimaxM2Detector, __init__, has_tool_call，涉及 `_safe_val, MinimaxM2Detector, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` added +922/-0 (922 lines); hunks: -0,0 +1,922; symbols: MiniMaxM2RMSNormTP, __init__, weight_loader, forward
  - `python/sglang/srt/function_call/minimax_m2.py` added +367/-0 (367 lines); hunks: -0,0 +1,367; symbols: _safe_val, MinimaxM2Detector, __init__, has_tool_call
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -0,0 +1,922 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/function_call/minimax_m2.py
@@ -0,0 +1,367 @@
+import ast
+import html
+import json
+import logging
+import re
+from typing import Any, Dict, List, Tuple
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` added +922/-0; `python/sglang/srt/function_call/minimax_m2.py` added +367/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/function_call_parser.py`, `python/sglang/srt/function_call/minimax_m2.py`, `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #12186 - improve mimax-m2 rmsnorm precision

- 链接: https://github.com/sgl-project/sglang/pull/12186
- 状态/时间: merged / 2025-10-27
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「improve mimax-m2 rmsnorm precision」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「improve mimax-m2 rmsnorm precision」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +1/-1 (2 lines); hunks: -122,7 +122,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +1/-1 (2 lines); hunks: -122,7 +122,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -122,7 +122,7 @@ def forward(
-        x = x.to(orig_dtype) * self.weight
+        x = (x * self.weight).to(orig_dtype)
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #12798 - Support capturing aux_hidden_states for minimax m2.

- 链接: https://github.com/sgl-project/sglang/pull/12798
- 状态/时间: merged / 2025-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `f1a9c72de3c1`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+34/-3，可读 patch 90 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Support capturing aux_hidden_states for minimax m2.」；模型线: MiniMax M2/M3 Series；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「Support capturing aux_hidden_states for minimax m2.」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +34/-3 (37 lines); hunks: -706,6 +706,9 @@ def layer_fn(idx, prefix: str) -> nn.Module:; -716,7 +719,7 @@ def forward(; symbols: layer_fn, get_input_embeddings, forward，涉及 `layer_fn, get_input_embeddings, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +34/-3 (37 lines); hunks: -706,6 +706,9 @@ def layer_fn(idx, prefix: str) -> nn.Module:; -716,7 +719,7 @@ def forward(; symbols: layer_fn, get_input_embeddings, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -706,6 +706,9 @@ def layer_fn(idx, prefix: str) -> nn.Module:
+        # For EAGLE3 support
+        self.layers_to_capture = []
@@ -716,7 +719,7 @@ def forward(
-    ) -> Union[torch.Tensor, PPProxyTensors]:
+    ) -> Union[torch.Tensor, PPProxyTensors, Tuple[torch.Tensor, list[torch.Tensor]]]:
@@ -728,6 +731,7 @@ def forward(
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +34/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #13297 - Fix: add missing get_embed_and_head in MiniMax M2 for Eagle3

- 链接: https://github.com/sgl-project/sglang/pull/13297
- 状态/时间: merged / 2025-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `b051d76dabb8`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-0，可读 patch 10 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix: add missing get_embed_and_head in MiniMax M2 for Eagle3」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「Fix: add missing get_embed_and_head in MiniMax M2 for Eagle3」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +3/-0 (3 lines); hunks: -821,6 +821,9 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optional[l...; symbols: set_eagle3_layers_to_capture, get_embed_and_head, forward，涉及 `set_eagle3_layers_to_capture, get_embed_and_head, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +3/-0 (3 lines); hunks: -821,6 +821,9 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optional[l...; symbols: set_eagle3_layers_to_capture, get_embed_and_head, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -821,6 +821,9 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optional[list[int]] = None):
+    def get_embed_and_head(self):
+        return self.model.embed_tokens.weight, self.lm_head.weight
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #13659 - Super tiny remove unused MiniMaxM2MLP class

- 链接: https://github.com/sgl-project/sglang/pull/13659
- 状态/时间: merged / 2025-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `3f1cfd87b6fd`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+0/-36，可读 patch 57 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Super tiny remove unused MiniMaxM2MLP class」；模型线: MiniMax M2/M3 Series；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「Super tiny remove unused MiniMaxM2MLP class」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +0/-36 (36 lines); hunks: -31,15 +31,13; -127,40 +125,6 @@ def forward(; symbols: forward, MiniMaxM2MLP, __init__, MiniMaxM2MoE，涉及 `forward, MiniMaxM2MLP, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +0/-36 (36 lines); hunks: -31,15 +31,13; -127,40 +125,6 @@ def forward(; symbols: forward, MiniMaxM2MLP, __init__, MiniMaxM2MoE
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -31,15 +31,13 @@
-from sglang.srt.layers.activation import SiluAndMul
-    MergedColumnParallelLinear,
@@ -127,40 +125,6 @@ def forward(
-class MiniMaxM2MLP(nn.Module):
-    def __init__(
-        self,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +0/-36
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #13892 - fix: correct usage of minimax-m2 deepep moe forward

- 链接: https://github.com/sgl-project/sglang/pull/13892
- 状态/时间: merged / 2025-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `e0e8a9963043`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-7，可读 patch 26 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「fix: correct usage of minimax-m2 deepep moe forward」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「fix: correct usage of minimax-m2 deepep moe forward」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +3/-7 (10 lines); hunks: -222,7 +222,7 @@ def forward_deepep(; -231,14 +231,10 @@ def forward_deepep(; symbols: forward_deepep，涉及 `forward_deepep`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +3/-7 (10 lines); hunks: -222,7 +222,7 @@ def forward_deepep(; -231,14 +231,10 @@ def forward_deepep(; symbols: forward_deepep
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -222,7 +222,7 @@ def forward_deepep(
-            topk_weights, topk_idx, _ = self.topk(
+            topk_output = self.topk(
@@ -231,14 +231,10 @@ def forward_deepep(
-            topk_weights, topk_idx, _ = self.topk.empty_topk_output(
-                hidden_states.shape[0], self.top_k
-            )
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +3/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #14047 - Optimize topk sigmoid in minimax_m2

- 链接: https://github.com/sgl-project/sglang/pull/14047
- 状态/时间: merged / 2025-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `3dabd609fb03`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+38/-13，可读 patch 149 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Optimize topk sigmoid in minimax_m2」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「Optimize topk sigmoid in minimax_m2」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +0/-3 (3 lines); hunks: -167,9 +167,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +0/-3 (3 lines); hunks: -167,9 +167,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -167,9 +167,6 @@ def __init__(
-            use_grouped_topk=True,  # TODO: Use "grouped top-k" flag only for hardcoded sigmoid scoring
-            num_expert_group=1,
-            topk_group=1,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/moe/topk.py`, `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15538 - Update MiniMax-M2 ToolCall and add MiniMax-M2.1 in Docs

- 链接: https://github.com/sgl-project/sglang/pull/15538
- 状态/时间: merged / 2025-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/minimax_m2.py`；关联提交 `5c64a20da7dd`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+254/-19，可读 patch 345 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Update MiniMax-M2 ToolCall and add MiniMax-M2.1 in Docs」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `python/sglang/srt/function_call/minimax_m2.py`；技术摘要: 覆盖「Update MiniMax-M2 ToolCall and add MiniMax-M2.1 in Docs」；主要实现面是 `python/sglang/srt/function_call/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/function_call/minimax_m2.py` modified +185/-17 (202 lines); hunks: -1,5 +1,3; -16,17 +14,6; symbols: _safe_val, MinimaxM2Detector, detect_and_parse, _convert_param_value，涉及 `_safe_val, MinimaxM2Detector, detect_and_parse`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/minimax_m2.py` modified +185/-17 (202 lines); hunks: -1,5 +1,3; -16,17 +14,6; symbols: _safe_val, MinimaxM2Detector, detect_and_parse, _convert_param_value
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/minimax_m2.py
@@ -1,5 +1,3 @@
-import ast
-import html
@@ -16,17 +14,6 @@
-def _safe_val(raw: str) -> Any:
-    raw = html.unescape(raw.strip())
-    try:
```

- 已读文件:
  - runtime: `python/sglang/srt/function_call/minimax_m2.py` modified +185/-17
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #14416 - Fusing RMSNormTP in minimax_m2

- 链接: https://github.com/sgl-project/sglang/pull/14416
- 状态/时间: merged / 2025-12-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `d17b9e639224`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+189/-2，可读 patch 219 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fusing RMSNormTP in minimax_m2」；模型线: MiniMax M2/M3 Series；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「Fusing RMSNormTP in minimax_m2」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +189/-2 (191 lines); hunks: -19,6 +19,8; -73,6 +75,164; symbols: rmsnorm_sumsq_kernel_serial, rmsnorm_apply_kernel_serial, rms_sumsq_serial, rms_apply_serial，涉及 `rmsnorm_sumsq_kernel_serial, rmsnorm_apply_kernel_serial, rms_sumsq_serial`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +189/-2 (191 lines); hunks: -19,6 +19,8; -73,6 +75,164; symbols: rmsnorm_sumsq_kernel_serial, rmsnorm_apply_kernel_serial, rms_sumsq_serial, rms_apply_serial
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -19,6 +19,8 @@
+import triton
+import triton.language as tl
@@ -73,6 +75,164 @@
+@triton.jit
+def rmsnorm_sumsq_kernel_serial(
+    x1_ptr,  # T* [B, D]
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +189/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #16483 - Optimizing all_reduce in RMSNormTP in minimax_m2

- 链接: https://github.com/sgl-project/sglang/pull/16483
- 状态/时间: merged / 2026-02-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `486c7de39f5c`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+8/-2，可读 patch 24 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Optimizing all_reduce in RMSNormTP in minimax_m2」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「Optimizing all_reduce in RMSNormTP in minimax_m2」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +8/-2 (10 lines); hunks: -166,7 +166,14 @@ def rms_sumsq_serial(x1: torch.Tensor, x2: torch.Tensor) ->...; -285,7 +292,6 @@ def forward(; symbols: rms_sumsq_serial, forward, forward_qk，涉及 `rms_sumsq_serial, forward, forward_qk`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +8/-2 (10 lines); hunks: -166,7 +166,14 @@ def rms_sumsq_serial(x1: torch.Tensor, x2: torch.Tensor) ->...; -285,7 +292,6 @@ def forward(; symbols: rms_sumsq_serial, forward, forward_qk
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -166,7 +166,14 @@ def rms_sumsq_serial(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
-    sum_sq = torch.empty(B + B2, device=x1.device, dtype=torch.float32)
+    # We found that custom all-reduce `sglang::cross_device_reduce_1stage`
+    # is much faster than the nccl all-reduce in torch.
+    # However, `should_custom_ar` checks if the reduced buffer is 16-byte aligned.
+    # RMSNormTP reduces a [B, 2] fp32 tensor, so we pad the total element count to
+    # satisfy the alignment requirement.
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +8/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18217 - [piecewise graph]: support MiniMax-M2

- 链接: https://github.com/sgl-project/sglang/pull/18217
- 状态/时间: merged / 2026-02-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `079fc8f3c591`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+28/-7，可读 patch 70 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[piecewise graph]: support MiniMax-M2」；模型线: MiniMax M2/M3 Series；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「[piecewise graph]: support MiniMax-M2」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +23/-7 (30 lines); hunks: -16,6 +16,7; -442,9 +443,14 @@ def op_select_experts(self, state):; symbols: op_select_experts, op_dispatch_a, op_dispatch_b, forward，涉及 `op_select_experts, op_dispatch_a, op_dispatch_b`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +23/-7 (30 lines); hunks: -16,6 +16,7; -442,9 +443,14 @@ def op_select_experts(self, state):; symbols: op_select_experts, op_dispatch_a, op_dispatch_b, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -16,6 +16,7 @@
+from contextlib import nullcontext
@@ -442,9 +443,14 @@ def op_select_experts(self, state):
-            with get_global_expert_distribution_recorder().with_current_layer(
-                self.layer_id
-            ):
+            ctx = (
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +23/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/quantization/fp8_kernel.py`, `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19443 - [AMD] [MiniMax-M2.5 Day 0] Add MiniMax-M2.5 nightly accuracy test

- 链接: https://github.com/sgl-project/sglang/pull/19443
- 状态/时间: merged / 2026-02-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi30x/test_minimax_m25_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_minimax_m25_eval_mi35x.py`；关联提交 `403195d59de0`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+653/-4，可读 patch 766 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] [MiniMax-M2.5 Day 0] Add MiniMax-M2.5 nightly accuracy test」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `test/registered/amd/accuracy/mi35x/test_minimax_m25_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_minimax_m25_eval_amd.py`；技术摘要: 覆盖「[AMD] [MiniMax-M2.5 Day 0] Add MiniMax-M2.5 nightly accuracy test」；主要实现面是 `test/registered/amd/accuracy/mi35x/test_minimax_m25_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_minimax_m25_eval_amd.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/accuracy/mi35x/test_minimax_m25_eval_mi35x.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: ModelConfig, __post_init__, get_display_name, get_one_example，涉及 `ModelConfig, __post_init__, get_display_name`；`test/registered/amd/accuracy/mi30x/test_minimax_m25_eval_amd.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: ModelConfig, __post_init__, get_display_name, get_one_example，涉及 `ModelConfig, __post_init__, get_display_name`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_minimax_m25_eval_mi35x.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: ModelConfig, __post_init__, get_display_name, get_one_example
  - `test/registered/amd/accuracy/mi30x/test_minimax_m25_eval_amd.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: ModelConfig, __post_init__, get_display_name, get_one_example
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_minimax_m25_eval_mi35x.py
@@ -0,0 +1,249 @@
+"""MI35x MiniMax-M2.5 GSM8K Completion Evaluation Test (8-GPU)
+Tests MiniMax-M2.5 with TP=8 + EP=8 configuration using few-shot completion
+benchmark on MI35x.
+Registry: nightly-amd-8-gpu-mi35x-minimax-m25 suite
+"""
+import ast
diff -- test/registered/amd/accuracy/mi30x/test_minimax_m25_eval_amd.py
@@ -0,0 +1,245 @@
+"""AMD MiniMax-M2.5 GSM8K Completion Evaluation Test (8-GPU)
+Tests MiniMax-M2.5 with TP=8 + EP=8 configuration using few-shot completion
+benchmark on MI325/MI300X.
+Registry: nightly-amd-accuracy-8-gpu-minimax-m25 suite
+"""
+import ast
```

- 已读文件:
  - tests: `test/registered/amd/accuracy/mi35x/test_minimax_m25_eval_mi35x.py` added +249/-0; `test/registered/amd/accuracy/mi30x/test_minimax_m25_eval_amd.py` added +245/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi30x/test_minimax_m25_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_minimax_m25_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19577 - [Feat] add PP Support for minimax-m2 series

- 链接: https://github.com/sgl-project/sglang/pull/19577
- 状态/时间: merged / 2026-03-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `2d183c4e6d32`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+35/-7，可读 patch 97 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Feat] add PP Support for minimax-m2 series」；模型线: MiniMax M2/M3 Series；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「[Feat] add PP Support for minimax-m2 series」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +35/-7 (42 lines); hunks: -54,7 +54,7; -967,6 +967,7 @@ def __init__(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +35/-7 (42 lines); hunks: -54,7 +54,7; -967,6 +967,7 @@ def __init__(; symbols: __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -54,7 +54,7 @@
-from sglang.srt.layers.utils import PPMissingLayer
+from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
@@ -967,6 +967,7 @@ def __init__(
+        self.pp_group = get_pp_group()
@@ -999,17 +1000,26 @@ def forward(
+        pp_proxy_tensors: Optional[PPProxyTensors] = None,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +35/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20083 - [Nightly] Replace MiniMax-M2 with MiniMax-M2.5

- 链接: https://github.com/sgl-project/sglang/pull/20083
- 状态/时间: merged / 2026-03-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/8-gpu-models/test_minimax_m25.py`；关联提交 `1aa6ab41deb5`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+12/-14，可读 patch 56 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Nightly] Replace MiniMax-M2 with MiniMax-M2.5」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `test/registered/8-gpu-models/test_minimax_m25.py`；技术摘要: 覆盖「[Nightly] Replace MiniMax-M2 with MiniMax-M2.5」；主要实现面是 `test/registered/8-gpu-models/test_minimax_m25.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_minimax_m25.py` renamed +12/-14 (26 lines); hunks: -9,32 +9,30; -43,10 +41,10 @@ def test_minimax_m2(self):; symbols: TestMiniMaxM2, for, TestMiniMaxM25, test_minimax_m2，涉及 `TestMiniMaxM2, for, TestMiniMaxM25`。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_minimax_m25.py` renamed +12/-14 (26 lines); hunks: -9,32 +9,30; -43,10 +41,10 @@ def test_minimax_m2(self):; symbols: TestMiniMaxM2, for, TestMiniMaxM25, test_minimax_m2
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_minimax_m25.py
@@ -9,32 +9,30 @@
-MINIMAX_M2_MODEL_PATH = "MiniMaxAI/MiniMax-M2"
+MINIMAX_M25_MODEL_PATH = "MiniMaxAI/MiniMax-M2.5"
-class TestMiniMaxM2(unittest.TestCase):
-    """Unified test class for MiniMax-M2 performance and accuracy.
+class TestMiniMaxM25(unittest.TestCase):
+    """Unified test class for MiniMax-M2.5 performance and accuracy.
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_minimax_m25.py` renamed +12/-14
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_minimax_m25.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19995 - Add packed_modules_mapping for MiniMax-M2

- 链接: https://github.com/sgl-project/sglang/pull/19995
- 状态/时间: merged / 2026-03-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `df1d046de2a1`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+12/-0，可读 patch 19 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add packed_modules_mapping for MiniMax-M2」；模型线: MiniMax M2/M3 Series；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「Add packed_modules_mapping for MiniMax-M2」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +12/-0 (12 lines); hunks: -941,6 +941,18 @@ def forward(; symbols: forward, MiniMaxM2ForCausalLM, __init__，涉及 `forward, MiniMaxM2ForCausalLM, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +12/-0 (12 lines); hunks: -941,6 +941,18 @@ def forward(; symbols: forward, MiniMaxM2ForCausalLM, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -941,6 +941,18 @@ def forward(
+    packed_modules_mapping = {
+        "qkv_proj": [
+            "q_proj",
+            "k_proj",
+            "v_proj",
+        ],
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +12/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20870 - [MiniMax M2] Fix KV cache scale loading

- 链接: https://github.com/sgl-project/sglang/pull/20870
- 状态/时间: merged / 2026-03-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `a3196d08b8f6`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+8/-0，可读 patch 19 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MiniMax M2] Fix KV cache scale loading」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「[MiniMax M2] Fix KV cache scale loading」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +8/-0 (8 lines); hunks: -1063,10 +1063,18 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +8/-0 (8 lines); hunks: -1063,10 +1063,18 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -1063,10 +1063,18 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+            _is_kv_scale = name.endswith(".k_scale") or name.endswith(".v_scale")
+                # Skip kv cache scales - maybe_remap_kv_scale_name expects the
+                # original checkpoint name (e.g. self_attn.k_proj.k_scale) to
+                # remap it to self_attn.attn.k_scale. Renaming k_proj -> qkv_proj
+                # here would break that pattern match.
+                if _is_kv_scale:
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +8/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20931 - [Bugifx] qwen3 rope parameter compatibility

- 链接: https://github.com/sgl-project/sglang/pull/20931
- 状态/时间: merged / 2026-03-20
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+4/-3，可读 patch 28 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Bugifx] qwen3 rope parameter compatibility」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/qwen3_moe.py`；技术摘要: 覆盖「[Bugifx] qwen3 rope parameter compatibility」；主要实现面是 `python/sglang/srt/models/qwen3_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/qwen3_moe.py` modified +4/-3 (7 lines); hunks: -78,6 +78,7; -566,7 +567,7 @@ def forward_prepare_native(; symbols: forward_prepare_native, apply_qk_norm_rope, __init__，涉及 `forward_prepare_native, apply_qk_norm_rope, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen3_moe.py` modified +4/-3 (7 lines); hunks: -78,6 +78,7; -566,7 +567,7 @@ def forward_prepare_native(; symbols: forward_prepare_native, apply_qk_norm_rope, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen3_moe.py
@@ -78,6 +78,7 @@
+from sglang.srt.utils.hf_transformers_utils import get_rope_config
@@ -566,7 +567,7 @@ def forward_prepare_native(
-            theta = self.config.rope_parameters["rope_theta"]
+            theta = self.rope_theta
@@ -691,8 +692,8 @@ def __init__(
-        rope_theta = config.rope_parameters["rope_theta"]
```

- 已读文件:
  - runtime: `python/sglang/srt/models/qwen3_moe.py` modified +4/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen3_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17695 - [NPU] enhance accuracy for model minimaxm2 from 16.5% to 95.5%

- 链接: https://github.com/sgl-project/sglang/pull/17695
- 状态/时间: merged / 2026-03-23
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+45/-1，可读 patch 61 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NPU] enhance accuracy for model minimaxm2 from 16.5% to 95.5%」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `test/registered/ascend/llm_models/test_ascend_minimax_m2.py`, `python/sglang/srt/hardware_backend/npu/moe/topk.py`, `python/sglang/test/ascend/test_ascend_utils.py`；技术摘要: 覆盖「[NPU] enhance accuracy for model minimaxm2 from 16.5% to 95.5%」；主要实现面是 `test/registered/ascend/llm_models/test_ascend_minimax_m2.py`, `python/sglang/srt/hardware_backend/npu/moe/topk.py`, `python/sglang/test/ascend/test_ascend_utils.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/ascend/llm_models/test_ascend_minimax_m2.py` added +43/-0 (43 lines); hunks: -0,0 +1,43; symbols: TestMiniMaxM2，涉及 `TestMiniMaxM2`；`python/sglang/srt/hardware_backend/npu/moe/topk.py` modified +1/-1 (2 lines); hunks: -26,7 +26,7 @@ def fused_topk_npu(; symbols: fused_topk_npu，涉及 `fused_topk_npu`；`python/sglang/test/ascend/test_ascend_utils.py` modified +1/-0 (1 lines); hunks: -148,6 +148,7。
- 代码 diff 细节:
  - `test/registered/ascend/llm_models/test_ascend_minimax_m2.py` added +43/-0 (43 lines); hunks: -0,0 +1,43; symbols: TestMiniMaxM2
  - `python/sglang/srt/hardware_backend/npu/moe/topk.py` modified +1/-1 (2 lines); hunks: -26,7 +26,7 @@ def fused_topk_npu(; symbols: fused_topk_npu
  - `python/sglang/test/ascend/test_ascend_utils.py` modified +1/-0 (1 lines); hunks: -148,6 +148,7
- 关键代码摘录:

```diff
diff -- test/registered/ascend/llm_models/test_ascend_minimax_m2.py
@@ -0,0 +1,43 @@
+import unittest
+from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
+from sglang.test.ascend.test_ascend_utils import MINIMAX_M2_WEIGHTS_PATH
+from sglang.test.ci.ci_register import register_npu_ci
+from sglang.test.test_utils import CustomTestCase
+register_npu_ci(
diff -- python/sglang/srt/hardware_backend/npu/moe/topk.py
@@ -26,7 +26,7 @@ def fused_topk_npu(
-    if not use_grouped_topk:
+    if not use_grouped_topk and correction_bias is None:
diff -- python/sglang/test/ascend/test_ascend_utils.py
@@ -148,6 +148,7 @@
+MINIMAX_M2_WEIGHTS_PATH = os.path.join(MODEL_WEIGHTS_DIR, "cyankiwi/MiniMax-M2-BF16")
```

- 已读文件:
  - tests: `test/registered/ascend/llm_models/test_ascend_minimax_m2.py` added +43/-0; `python/sglang/test/ascend/test_ascend_utils.py` modified +1/-0
  - runtime: `python/sglang/srt/hardware_backend/npu/moe/topk.py` modified +1/-1
- 验证与风险: diff 自带测试面 `python/sglang/test/ascend/test_ascend_utils.py`, `test/registered/ascend/llm_models/test_ascend_minimax_m2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20905 - [NPU][ModelSlim] adapt w2 quant layer for Minimax2.5

- 链接: https://github.com/sgl-project/sglang/pull/20905
- 状态/时间: merged / 2026-03-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `1b4933d45d93`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+22/-30，可读 patch 67 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NPU][ModelSlim] adapt w2 quant layer for Minimax2.5」；模型线: MiniMax M2/M3 Series；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「[NPU][ModelSlim] adapt w2 quant layer for Minimax2.5」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +1/-1 (2 lines); hunks: -713,7 +713,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +1/-1 (2 lines); hunks: -713,7 +713,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -713,7 +713,7 @@ def __init__(
-            prefix=add_prefix("mlp", prefix),
+            prefix=add_prefix("block_sparse_moe", prefix),
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/quantization/modelslim/modelslim.py`, `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21241 - [bugfix] Fix rope theta config for MiniMax after transformers v5 update

- 链接: https://github.com/sgl-project/sglang/pull/21241
- 状态/时间: merged / 2026-03-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `b91f78d255d8`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-3，可读 patch 32 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[bugfix] Fix rope theta config for MiniMax after transformers v5 update」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「[bugfix] Fix rope theta config for MiniMax after transformers v5 update」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +3/-3 (6 lines); hunks: -73,6 +73,7; -570,7 +571,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +3/-3 (6 lines); hunks: -73,6 +73,7; -570,7 +571,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -73,6 +73,7 @@
+from sglang.srt.utils.hf_transformers_utils import get_rope_config
@@ -570,7 +571,7 @@ def __init__(
-        self.rope_theta = config.rope_theta
+        self.rope_theta, self.rope_scaling = get_rope_config(config)
@@ -600,13 +601,12 @@ def __init__(
-        rope_scaling = getattr(config, "rope_scaling", None)
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19652 - [Feature] NVFP4 Marlin fallback for non-Blackwell GPUs (SM75+)

- 链接: https://github.com/sgl-project/sglang/pull/19652
- 状态/时间: merged / 2026-04-03
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 16 个文件，+1410/-95，可读 patch 1875 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Feature] NVFP4 Marlin fallback for non-Blackwell GPUs (SM75+)」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/layers/quantization/marlin_utils_fp4.py`, `python/sglang/srt/layers/quantization/modelopt_quant.py`, `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py`；技术摘要: 覆盖「[Feature] NVFP4 Marlin fallback for non-Blackwell GPUs (SM75+)」；主要实现面是 `python/sglang/srt/layers/quantization/marlin_utils_fp4.py`, `python/sglang/srt/layers/quantization/modelopt_quant.py`, `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/quantization/marlin_utils_fp4.py` added +320/-0 (320 lines); hunks: -0,0 +1,320; symbols: is_fp4_marlin_supported, should_use_fp4_marlin_fallback, nvfp4_marlin_process_scales, nvfp4_marlin_process_global_scale，涉及 `is_fp4_marlin_supported, should_use_fp4_marlin_fallback, nvfp4_marlin_process_scales`；`python/sglang/srt/layers/quantization/modelopt_quant.py` modified +82/-7 (89 lines); hunks: -40,6 +40,11; -1128,7 +1133,7 @@ def get_supported_act_dtypes(cls) -> List[torch.dtype]:; symbols: get_supported_act_dtypes, get_min_capability, common_group_size, create_weights，涉及 `get_supported_act_dtypes, get_min_capability, common_group_size`；`python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py` modified +66/-8 (74 lines); hunks: -17,6 +17,10; -38,19 +42,27; symbols: CompressedTensorsW4A4Nvfp4MoE, __init__, get_min_capability, create_weights，涉及 `CompressedTensorsW4A4Nvfp4MoE, __init__, get_min_capability`；`python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py` modified +33/-10 (43 lines); hunks: -23,6 +23,13 @@ def get_scalar_type(num_bits: int, has_zp: bool):; -46,6 +53,8 @@ def fused_marlin_moe(; symbols: get_scalar_type, _get_fp4_scalar_type, fused_marlin_moe，涉及 `get_scalar_type, _get_fp4_scalar_type, fused_marlin_moe`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/quantization/marlin_utils_fp4.py` added +320/-0 (320 lines); hunks: -0,0 +1,320; symbols: is_fp4_marlin_supported, should_use_fp4_marlin_fallback, nvfp4_marlin_process_scales, nvfp4_marlin_process_global_scale
  - `python/sglang/srt/layers/quantization/modelopt_quant.py` modified +82/-7 (89 lines); hunks: -40,6 +40,11; -1128,7 +1133,7 @@ def get_supported_act_dtypes(cls) -> List[torch.dtype]:; symbols: get_supported_act_dtypes, get_min_capability, common_group_size, create_weights
  - `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py` modified +66/-8 (74 lines); hunks: -17,6 +17,10; -38,19 +42,27; symbols: CompressedTensorsW4A4Nvfp4MoE, __init__, get_min_capability, create_weights
  - `python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py` modified +33/-10 (43 lines); hunks: -23,6 +23,13 @@ def get_scalar_type(num_bits: int, has_zp: bool):; -46,6 +53,8 @@ def fused_marlin_moe(; symbols: get_scalar_type, _get_fp4_scalar_type, fused_marlin_moe
  - `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py` modified +32/-1 (33 lines); hunks: -16,6 +16,10; -34,7 +38,7 @@ def __init__(self):; symbols: __init__, get_min_capability, create_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/quantization/marlin_utils_fp4.py
@@ -0,0 +1,320 @@
+# SPDX-License-Identifier: Apache-2.0
+# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py
+"""NVFP4 Marlin fallback: run FP4-quantized models on non-Blackwell GPUs via Marlin kernel."""
+import logging
+from typing import Optional
+import torch
diff -- python/sglang/srt/layers/quantization/modelopt_quant.py
@@ -40,6 +40,11 @@
+from sglang.srt.layers.quantization.marlin_utils_fp4 import (
+    prepare_fp4_layer_for_marlin,
+    prepare_moe_fp4_layer_for_marlin,
+    should_use_fp4_marlin_fallback,
+)
@@ -1128,7 +1133,7 @@ def get_supported_act_dtypes(cls) -> List[torch.dtype]:
diff -- python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py
@@ -17,6 +17,10 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/quantization/marlin_utils_fp4.py` added +320/-0; `python/sglang/srt/layers/quantization/modelopt_quant.py` modified +82/-7; `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py` modified +66/-8; `python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py` modified +33/-10; `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py` modified +32/-1; `python/sglang/srt/layers/moe/moe_runner/marlin.py` modified +9/-1
  - tests: `test/registered/quant/test_nvfp4_marlin_fallback.py` added +788/-0
- 验证与风险: diff 自带测试面 `test/registered/quant/test_nvfp4_marlin_fallback.py`, `test/registered/unit/model_loader/test_modelopt_loader.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21524 - [AMD] Add MiniMax-M2.5 nightly perf benchmarks for MI30x and MI35x

- 链接: https://github.com/sgl-project/sglang/pull/21524
- 状态/时间: merged / 2026-04-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/perf/mi30x/test_minimax_m25_perf_amd.py`, `test/registered/amd/perf/mi35x/test_minimax_m25_perf_mi35x.py`；关联提交 `d07d0a15ceb8`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+338/-4，可读 patch 400 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Add MiniMax-M2.5 nightly perf benchmarks for MI30x and MI35x」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `test/registered/amd/perf/mi35x/test_minimax_m25_perf_mi35x.py`, `test/registered/amd/perf/mi30x/test_minimax_m25_perf_amd.py`；技术摘要: 覆盖「[AMD] Add MiniMax-M2.5 nightly perf benchmarks for MI30x and MI35x」；主要实现面是 `test/registered/amd/perf/mi35x/test_minimax_m25_perf_mi35x.py`, `test/registered/amd/perf/mi30x/test_minimax_m25_perf_amd.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/perf/mi35x/test_minimax_m25_perf_mi35x.py` added +146/-0 (146 lines); hunks: -0,0 +1,146; symbols: generate_simple_markdown_report, TestNightlyMiniMaxM25PerformanceMI35x, setUpClass, test_bench_minimax_m25，涉及 `generate_simple_markdown_report, TestNightlyMiniMaxM25PerformanceMI35x, setUpClass`；`test/registered/amd/perf/mi30x/test_minimax_m25_perf_amd.py` added +140/-0 (140 lines); hunks: -0,0 +1,140; symbols: generate_simple_markdown_report, TestNightlyMiniMaxM25Performance, setUpClass, test_bench_minimax_m25，涉及 `generate_simple_markdown_report, TestNightlyMiniMaxM25Performance, setUpClass`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_minimax_m25_perf_mi35x.py` added +146/-0 (146 lines); hunks: -0,0 +1,146; symbols: generate_simple_markdown_report, TestNightlyMiniMaxM25PerformanceMI35x, setUpClass, test_bench_minimax_m25
  - `test/registered/amd/perf/mi30x/test_minimax_m25_perf_amd.py` added +140/-0 (140 lines); hunks: -0,0 +1,140; symbols: generate_simple_markdown_report, TestNightlyMiniMaxM25Performance, setUpClass, test_bench_minimax_m25
- 关键代码摘录:

```diff
diff -- test/registered/amd/perf/mi35x/test_minimax_m25_perf_mi35x.py
@@ -0,0 +1,146 @@
+"""MI35x Nightly performance benchmark for MiniMax-M2.5 (8-GPU).
+This test benchmarks MiniMax-M2.5 with TP=8 + EP=8 configuration on MI35x.
+The model path can be configured via MINIMAX_M25_MODEL_PATH environment variable.
+Registry: nightly-perf-8-gpu-mi35x-minimax-m25 suite
+Example usage:
+    python -m pytest test_minimax_m25_perf_mi35x.py -v
diff -- test/registered/amd/perf/mi30x/test_minimax_m25_perf_amd.py
@@ -0,0 +1,140 @@
+"""Nightly performance benchmark for MiniMax-M2.5 on MI325/MI300X (8-GPU).
+This test benchmarks MiniMax-M2.5 with TP=8 + EP=8 configuration.
+The model path can be configured via MINIMAX_M25_MODEL_PATH environment variable.
+Registry: nightly-perf-8-gpu-minimax-m25 suite
+Example usage:
+    python -m pytest test_minimax_m25_perf_amd.py -v
```

- 已读文件:
  - tests: `test/registered/amd/perf/mi35x/test_minimax_m25_perf_mi35x.py` added +146/-0; `test/registered/amd/perf/mi30x/test_minimax_m25_perf_amd.py` added +140/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/perf/mi30x/test_minimax_m25_perf_amd.py`, `test/registered/amd/perf/mi35x/test_minimax_m25_perf_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21792 - [CI] Add basic unit test for Minimax-M2.5

- 链接: https://github.com/sgl-project/sglang/pull/21792
- 状态/时间: merged / 2026-04-06
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+84/-0，可读 patch 85 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Add basic unit test for Minimax-M2.5」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `test/registered/8-gpu-models/test_minimax_m25_basic.py`；技术摘要: 覆盖「[CI] Add basic unit test for Minimax-M2.5」；主要实现面是 `test/registered/8-gpu-models/test_minimax_m25_basic.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_minimax_m25_basic.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: TestMiniMaxM25Basic, setUpClass, tearDownClass, test_a_gsm8k，涉及 `TestMiniMaxM25Basic, setUpClass, tearDownClass`。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_minimax_m25_basic.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: TestMiniMaxM25Basic, setUpClass, tearDownClass, test_a_gsm8k
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_minimax_m25_basic.py
@@ -0,0 +1,84 @@
+import unittest
+from types import SimpleNamespace
+from sglang.srt.utils import kill_process_tree
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.few_shot_gsm8k import run_eval as run_eval_few_shot_gsm8k
+from sglang.test.send_one import BenchArgs, send_one_prompt
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_minimax_m25_basic.py` added +84/-0
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_minimax_m25_basic.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20919 - [NPU] Support dp-attention for MiniMax2.5

- 链接: https://github.com/sgl-project/sglang/pull/20919
- 状态/时间: merged / 2026-04-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `ae38b24cc358`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+104/-40，可读 patch 298 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NPU] Support dp-attention for MiniMax2.5」；模型线: MiniMax M2/M3 Series；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「[NPU] Support dp-attention for MiniMax2.5」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +82/-39 (121 lines); hunks: -30,7 +30,6; -41,6 +40,12; symbols: MiniMaxM2RMSNormTP, __init__, weight_loader, forward，涉及 `MiniMaxM2RMSNormTP, __init__, weight_loader`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +82/-39 (121 lines); hunks: -30,7 +30,6; -41,6 +40,12; symbols: MiniMaxM2RMSNormTP, __init__, weight_loader, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -30,7 +30,6 @@
-    get_tensor_model_parallel_rank,
@@ -41,6 +40,12 @@
+from sglang.srt.layers.dp_attention import (
+    attn_tp_all_reduce,
+    get_attention_tp_rank,
+    get_attention_tp_size,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +82/-39
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/hardware_backend/npu/moe/topk.py`, `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20067 - MiniMax-M2.5 - Support dp attention, dp reduce scatter, FP4 all gather, AR fusion in prepare_attn

- 链接: https://github.com/sgl-project/sglang/pull/20067
- 状态/时间: merged / 2026-04-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`, `test/registered/8-gpu-models/test_minimax_m25.py`；关联提交 `7dbd0dd9f01a`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+39/-6，可读 patch 106 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「MiniMax-M2.5 - Support dp attention, dp reduce scatter, FP4 all gather, AR fusion in prepare_attn」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/minimax_m2.py`, `test/registered/8-gpu-models/test_minimax_m25.py`；技术摘要: 覆盖「MiniMax-M2.5 - Support dp attention, dp reduce scatter, FP4 all gather, AR fusion in prepare_attn」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`, `test/registered/8-gpu-models/test_minimax_m25.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +25/-6 (31 lines); hunks: -53,10 +53,13; -417,12 +420,20 @@ def forward_normal(; symbols: forward_normal, forward_prepare, forward_core, __init__，涉及 `forward_normal, forward_prepare, forward_core`；`test/registered/8-gpu-models/test_minimax_m25.py` modified +10/-0 (10 lines); hunks: -29,6 +29,10 @@ def test_minimax_m25(self):; -37,6 +41,12 @@ def test_minimax_m25(self):; symbols: test_minimax_m25，涉及 `test_minimax_m25`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +25/-6 (31 lines); hunks: -53,10 +53,13; -417,12 +420,20 @@ def forward_normal(; symbols: forward_normal, forward_prepare, forward_core, __init__
  - `test/registered/8-gpu-models/test_minimax_m25.py` modified +10/-0 (10 lines); hunks: -29,6 +29,10 @@ def test_minimax_m25(self):; -37,6 +41,12 @@ def test_minimax_m25(self):; symbols: test_minimax_m25
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -53,10 +53,13 @@
+from sglang.srt.layers.moe import (
+    get_moe_a2a_backend,
+    should_use_flashinfer_cutlass_moe_fp4_allgather,
+)
-from sglang.srt.layers.moe.utils import get_moe_a2a_backend
@@ -417,12 +420,20 @@ def forward_normal(
diff -- test/registered/8-gpu-models/test_minimax_m25.py
@@ -29,6 +29,10 @@ def test_minimax_m25(self):
+        dp_attn_args = base_args + [
+            "--enable-dp-attention",
+            "--dp=8",
+        ]
@@ -37,6 +41,12 @@ def test_minimax_m25(self):
+            ModelLaunchSettings(
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +25/-6
  - tests: `test/registered/8-gpu-models/test_minimax_m25.py` modified +10/-0
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_minimax_m25.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20967 - 【BugFix】fix the bug of minimax_m2.5 model that causes repeated outputs when using tp16

- 链接: https://github.com/sgl-project/sglang/pull/20967
- 状态/时间: merged / 2026-04-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `84194c25c1cd`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+34/-10，可读 patch 73 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「【BugFix】fix the bug of minimax_m2.5 model that causes repeated outputs when using tp16」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「【BugFix】fix the bug of minimax_m2.5 model that causes repeated outputs when using tp16」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +34/-10 (44 lines); hunks: -253,27 +253,47 @@ def rms_apply_serial(; -641,10 +661,14 @@ def __init__(; symbols: rms_apply_serial, MiniMaxM2RMSNormTP, __init__, weight_loader，涉及 `rms_apply_serial, MiniMaxM2RMSNormTP, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +34/-10 (44 lines); hunks: -253,27 +253,47 @@ def rms_apply_serial(; -641,10 +661,14 @@ def __init__(; symbols: rms_apply_serial, MiniMaxM2RMSNormTP, __init__, weight_loader
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -253,27 +253,47 @@ def rms_apply_serial(
-    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
+    def __init__(self, hidden_size: int, num_heads: int, eps: float = 1e-6) -> None:
+        # Align with QKVParallelLinear pattern
+        if self.attn_tp_size >= num_heads:
+            assert (
+                self.attn_tp_size % num_heads == 0
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +34/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20673 - [Feature][JIT Kernel] Fused TP QK norm For Minimax

- 链接: https://github.com/sgl-project/sglang/pull/20673
- 状态/时间: merged / 2026-04-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `314d6ecf0880`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 11 个文件，+923/-82，可读 patch 1277 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Feature][JIT Kernel] Fused TP QK norm For Minimax」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「[Feature][JIT Kernel] Fused TP QK norm For Minimax」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +113/-21 (134 lines); hunks: -17,17 +17,23; -42,6 +48,7; symbols: forward, fused_tp_qknorm, MiniMaxM2QKRMSNorm, __init__，涉及 `forward, fused_tp_qknorm, MiniMaxM2QKRMSNorm`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +113/-21 (134 lines); hunks: -17,17 +17,23; -42,6 +48,7; symbols: forward, fused_tp_qknorm, MiniMaxM2QKRMSNorm, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -17,17 +17,23 @@
-from typing import Iterable, Optional, Set, Tuple, Union
+from functools import lru_cache
+from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union
+from sglang.jit_kernel.all_reduce import (
+    fused_parallel_qknorm,
+    get_fused_parallel_qknorm_max_occupancy,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +113/-21
- 验证与风险: diff 自带测试面 `python/sglang/jit_kernel/tests/test_custom_all_reduce.py`, `python/sglang/jit_kernel/tests/test_tp_qknorm.py`, `python/sglang/jit_kernel/tests/utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22722 - [AMD] Add MiniMax-M2.7 accuracy and performance nightly tests

- 链接: https://github.com/sgl-project/sglang/pull/22722
- 状态/时间: merged / 2026-04-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`, `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_minimax_m27_eval_mi35x.py`, `test/registered/amd/perf/mi30x/test_minimax_m27_perf_amd.py`, `test/registered/amd/perf/mi35x/test_minimax_m27_perf_mi35x.py`；关联提交 `eab045b2b74e`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+805/-113，可读 patch 1069 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Add MiniMax-M2.7 accuracy and performance nightly tests」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/minimax_m2.py`, `test/registered/amd/accuracy/mi35x/test_minimax_m27_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py`；技术摘要: 覆盖「[AMD] Add MiniMax-M2.7 accuracy and performance nightly tests」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`, `test/registered/amd/accuracy/mi35x/test_minimax_m27_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +7/-1 (8 lines); hunks: -33,7 +33,6; -81,9 +80,16；`test/registered/amd/accuracy/mi35x/test_minimax_m27_eval_mi35x.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: ModelConfig, __post_init__, get_display_name, get_one_example，涉及 `ModelConfig, __post_init__, get_display_name`；`test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: ModelConfig, __post_init__, get_display_name, get_one_example，涉及 `ModelConfig, __post_init__, get_display_name`；`test/registered/amd/perf/mi35x/test_minimax_m27_perf_mi35x.py` added +146/-0 (146 lines); hunks: -0,0 +1,146; symbols: generate_simple_markdown_report, TestNightlyMiniMaxM27PerformanceMI35x, setUpClass, test_bench_minimax_m27，涉及 `generate_simple_markdown_report, TestNightlyMiniMaxM27PerformanceMI35x, setUpClass`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +7/-1 (8 lines); hunks: -33,7 +33,6; -81,9 +80,16
  - `test/registered/amd/accuracy/mi35x/test_minimax_m27_eval_mi35x.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: ModelConfig, __post_init__, get_display_name, get_one_example
  - `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: ModelConfig, __post_init__, get_display_name, get_one_example
  - `test/registered/amd/perf/mi35x/test_minimax_m27_perf_mi35x.py` added +146/-0 (146 lines); hunks: -0,0 +1,146; symbols: generate_simple_markdown_report, TestNightlyMiniMaxM27PerformanceMI35x, setUpClass, test_bench_minimax_m27
  - `test/registered/amd/perf/mi30x/test_minimax_m27_perf_amd.py` added +140/-0 (140 lines); hunks: -0,0 +1,140; symbols: generate_simple_markdown_report, TestNightlyMiniMaxM27Performance, setUpClass, test_bench_minimax_m27
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -33,7 +33,6 @@
-    get_bool_env_var,
@@ -81,9 +80,16 @@
+# get_bool_env_var is defined in sglang.srt.utils.common, not sglang.srt.distributed.
+# Importing from the wrong module causes this file to fail import, which prevents the
+# native MiniMaxM2ForCausalLM from registering in ModelRegistry. The fallback to the
+# transformers wrapper then crashes on config.rope_parameters (transformers v5 issue).
diff -- test/registered/amd/accuracy/mi35x/test_minimax_m27_eval_mi35x.py
@@ -0,0 +1,249 @@
+"""MI35x MiniMax-M2.7 GSM8K Completion Evaluation Test (8-GPU)
+Tests MiniMax-M2.7 with TP=8 + EP=8 configuration using few-shot completion
+benchmark on MI35x.
+Registry: nightly-amd-8-gpu-mi35x-minimax-m27 suite
+"""
+import ast
diff -- test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py
@@ -0,0 +1,245 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +7/-1
  - tests: `test/registered/amd/accuracy/mi35x/test_minimax_m27_eval_mi35x.py` added +249/-0; `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py` added +245/-0; `test/registered/amd/perf/mi35x/test_minimax_m27_perf_mi35x.py` added +146/-0; `test/registered/amd/perf/mi30x/test_minimax_m27_perf_amd.py` added +140/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_minimax_m27_eval_mi35x.py`, `test/registered/amd/perf/mi30x/test_minimax_m27_perf_amd.py`, `test/registered/amd/perf/mi35x/test_minimax_m27_perf_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22432 - [NPU] add split_qkv_tp_rmsnorm_rope ops for minimax2

- 链接: https://github.com/sgl-project/sglang/pull/22432
- 状态/时间: closed / 2026-04-27
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+69/-11，可读补丁 154 行。

- `python/sglang/srt/models/minimax_m2.py` modified +69/-11 (80 lines); hunks: -17,7 +17,7; -42,6 +42,7; symbols: forward_prepare, forward_prepare_npu, forward_core, forward

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -17,7 +17,7 @@
-from typing import Iterable, Optional, Set, Tuple, Union
+from typing import Iterable, List, Optional, Set, Tuple, Union
@@ -42,6 +42,7 @@
+    get_attention_tp_group,
@@ -76,10 +77,16 @@
+    is_npu,
```

### PR #23190 - [NPU] add split_qkv_tp_rmsnorm_rope ops for minimax2 & fix eagle3 hidden states capture in dp attn mode

- 链接: https://github.com/sgl-project/sglang/pull/23190
- 状态/时间: merged / 2026-04-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `3553fd032251`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+66/-10，可读 patch 133 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NPU] add split_qkv_tp_rmsnorm_rope ops for minimax2 & fix eagle3 hidden states capture in dp attn mode」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「[NPU] add split_qkv_tp_rmsnorm_rope ops for minimax2 & fix eagle3 hidden states capture in dp attn mode」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +66/-10 (76 lines); hunks: -18,7 +18,7; -93,13 +93,18; symbols: forward_prepare, forward_prepare_npu, forward_core, forward，涉及 `forward_prepare, forward_prepare_npu, forward_core`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +66/-10 (76 lines); hunks: -18,7 +18,7; -93,13 +93,18; symbols: forward_prepare, forward_prepare_npu, forward_core, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -18,7 +18,7 @@
-from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union
+from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union
@@ -93,13 +93,18 @@
+    is_npu,
+_is_npu = is_npu()
+if _is_npu:
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +66/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25197 - ci: decouple stage and runner for cuda registry

- 链接: https://github.com/sgl-project/sglang/pull/25197
- 状态/时间: merged / 2026-05-14
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 261 个文件，+388/-293，可读 patch 2625 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「ci: decouple stage and runner for cuda registry」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `test/registered/layers/test_fla_layernorm_guard.py`, `test/registered/models/test_dummy_grok_models.py`, `test/registered/models/test_ministral3_models.py`；技术摘要: 覆盖「ci: decouple stage and runner for cuda registry」；主要实现面是 `test/registered/layers/test_fla_layernorm_guard.py`, `test/registered/models/test_dummy_grok_models.py`, `test/registered/models/test_ministral3_models.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/layers/test_fla_layernorm_guard.py` modified +2/-1 (3 lines); hunks: -19,7 +19,8；`test/registered/models/test_dummy_grok_models.py` modified +2/-1 (3 lines); hunks: -5,7 +5,8；`test/registered/models/test_ministral3_models.py` modified +2/-1 (3 lines); hunks: -8,7 +8,8；`test/registered/models/test_ministral4_models.py` modified +2/-1 (3 lines); hunks: -8,7 +8,8。
- 代码 diff 细节:
  - `test/registered/layers/test_fla_layernorm_guard.py` modified +2/-1 (3 lines); hunks: -19,7 +19,8
  - `test/registered/models/test_dummy_grok_models.py` modified +2/-1 (3 lines); hunks: -5,7 +5,8
  - `test/registered/models/test_ministral3_models.py` modified +2/-1 (3 lines); hunks: -8,7 +8,8
  - `test/registered/models/test_ministral4_models.py` modified +2/-1 (3 lines); hunks: -8,7 +8,8
  - `test/registered/models/test_nvidia_nemotron_3_nano.py` modified +2/-1 (3 lines); hunks: -6,7 +6,8
- 关键代码摘录:

```diff
diff -- test/registered/layers/test_fla_layernorm_guard.py
@@ -19,7 +19,8 @@
-    suite="stage-b-test-2-gpu-large",
+    stage="stage-b",
+    runner_config="2-gpu-large",
diff -- test/registered/models/test_dummy_grok_models.py
@@ -5,7 +5,8 @@
-    suite="stage-b-test-2-gpu-large",
+    stage="stage-b",
+    runner_config="2-gpu-large",
diff -- test/registered/models/test_ministral3_models.py
@@ -8,7 +8,8 @@
-    suite="stage-b-test-1-gpu-small",
+    stage="stage-b",
+    runner_config="1-gpu-small",
diff -- test/registered/models/test_ministral4_models.py
@@ -8,7 +8,8 @@
-    suite="stage-b-test-2-gpu-large",
```

- 已读文件:
  - tests: `test/registered/layers/test_fla_layernorm_guard.py` modified +2/-1; `test/registered/models/test_dummy_grok_models.py` modified +2/-1; `test/registered/models/test_ministral3_models.py` modified +2/-1; `test/registered/models/test_ministral4_models.py` modified +2/-1; `test/registered/models/test_nvidia_nemotron_3_nano.py` modified +2/-1; `test/registered/layers/mamba/test_causal_conv1d.py` modified +1/-1
- 验证与风险: diff 自带测试面 `python/sglang/test/ci/ci_register.py`, `test/registered/4-gpu-models/test_deepseek_v3_cutedsl_4gpu.py`, `test/registered/4-gpu-models/test_gpt_oss_4gpu.py`, `test/registered/4-gpu-models/test_nvidia_nemotron_3_super_nvfp4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #25236 - ci: H200 conditional split + dsv4 est_time recalibration (h200 partition 6→2)

- 链接: https://github.com/sgl-project/sglang/pull/25236
- 状态/时间: merged / 2026-05-14
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 13 个文件，+13/-13，可读 patch 117 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「ci: H200 conditional split + dsv4 est_time recalibration (h200 partition 6→2)」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `test/registered/8-gpu-models/test_deepseek_v32_indexcache.py`, `test/registered/8-gpu-models/test_deepseek_v3_mtp.py`, `test/registered/8-gpu-models/test_dsa_models_mtp.py`；技术摘要: 覆盖「ci: H200 conditional split + dsv4 est_time recalibration (h200 partition 6→2)」；主要实现面是 `test/registered/8-gpu-models/test_deepseek_v32_indexcache.py`, `test/registered/8-gpu-models/test_deepseek_v3_mtp.py`, `test/registered/8-gpu-models/test_dsa_models_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_deepseek_v32_indexcache.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7；`test/registered/8-gpu-models/test_deepseek_v3_mtp.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7；`test/registered/8-gpu-models/test_dsa_models_mtp.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7；`test/registered/8-gpu-models/test_mimo_models.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7; symbols: TestMiMoV2Flash，涉及 `TestMiMoV2Flash`。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_deepseek_v32_indexcache.py` modified +1/-1 (2 lines); hunks: -13,7 +13,7
  - `test/registered/8-gpu-models/test_deepseek_v3_mtp.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7
  - `test/registered/8-gpu-models/test_dsa_models_mtp.py` modified +1/-1 (2 lines); hunks: -17,7 +17,7
  - `test/registered/8-gpu-models/test_mimo_models.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7; symbols: TestMiMoV2Flash
  - `test/registered/8-gpu-models/test_minimax_m25_basic.py` modified +1/-1 (2 lines); hunks: -14,7 +14,7
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_deepseek_v32_indexcache.py
@@ -13,7 +13,7 @@
-register_cuda_ci(est_time=492, stage="stage-c", runner_config="8-gpu-h200")
+register_cuda_ci(est_time=450, suite="nightly-8-gpu-h200", nightly=True)
diff -- test/registered/8-gpu-models/test_deepseek_v3_mtp.py
@@ -17,7 +17,7 @@
-register_cuda_ci(est_time=309, stage="stage-c", runner_config="8-gpu-h200")
+register_cuda_ci(est_time=300, stage="stage-c", runner_config="8-gpu-h200")
diff -- test/registered/8-gpu-models/test_dsa_models_mtp.py
@@ -17,7 +17,7 @@
-    est_time=1048,
+    est_time=1030,
diff -- test/registered/8-gpu-models/test_mimo_models.py
@@ -6,7 +6,7 @@
-register_cuda_ci(est_time=610, stage="stage-c", runner_config="8-gpu-h200")
+register_cuda_ci(est_time=500, stage="stage-c", runner_config="8-gpu-h200")
diff -- test/registered/8-gpu-models/test_minimax_m25_basic.py
@@ -14,7 +14,7 @@
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_deepseek_v32_indexcache.py` modified +1/-1; `test/registered/8-gpu-models/test_deepseek_v3_mtp.py` modified +1/-1; `test/registered/8-gpu-models/test_dsa_models_mtp.py` modified +1/-1; `test/registered/8-gpu-models/test_mimo_models.py` modified +1/-1; `test/registered/8-gpu-models/test_minimax_m25_basic.py` modified +1/-1; `test/registered/8-gpu-models/test_nvidia_nemotron_3_super_bf16.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_deepseek_v32_indexcache.py`, `test/registered/8-gpu-models/test_deepseek_v3_mtp.py`, `test/registered/8-gpu-models/test_dsa_models_mtp.py`, `test/registered/8-gpu-models/test_mimo_models.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #25420 - [CI] Rename basic CI `stage-a/b/c` -> `base-a/b/c` for symmetry with extra CI

- 链接: https://github.com/sgl-project/sglang/pull/25420
- 状态/时间: merged / 2026-05-16
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 473 个文件，+746/-747，可读 patch 5614 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Rename basic CI `stage-a/b/c` -> `base-a/b/c` for symmetry with extra CI」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `.github/workflows/pr-test-multimodal-gen.yml`, `test/registered/bench_fn/test_bench_serving_reasoning_stream.py`, `test/registered/function_call/test_kimik2_detector.py`；技术摘要: 覆盖「[CI] Rename basic CI `stage-a/b/c` -> `base-a/b/c` for symmetry with extra CI」；主要实现面是 `.github/workflows/pr-test-multimodal-gen.yml`, `test/registered/bench_fn/test_bench_serving_reasoning_stream.py`, `test/registered/function_call/test_kimik2_detector.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `.github/workflows/pr-test-multimodal-gen.yml` modified +7/-7 (14 lines); hunks: -31,7 +31,7 @@ on:; -42,7 +42,7 @@ env:；`test/registered/bench_fn/test_bench_serving_reasoning_stream.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7; symbols: _free_port，涉及 `_free_port`；`test/registered/function_call/test_kimik2_detector.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7; symbols: _make_tool，涉及 `_make_tool`；`test/registered/layers/mamba/test_causal_conv1d.py` modified +1/-1 (2 lines); hunks: -2,7 +2,7。
- 代码 diff 细节:
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +7/-7 (14 lines); hunks: -31,7 +31,7 @@ on:; -42,7 +42,7 @@ env:
  - `test/registered/bench_fn/test_bench_serving_reasoning_stream.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7; symbols: _free_port
  - `test/registered/function_call/test_kimik2_detector.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7; symbols: _make_tool
  - `test/registered/layers/mamba/test_causal_conv1d.py` modified +1/-1 (2 lines); hunks: -2,7 +2,7
  - `test/registered/layers/mamba/test_mamba2_mixer.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7
- 关键代码摘录:

```diff
diff -- .github/workflows/pr-test-multimodal-gen.yml
@@ -31,7 +31,7 @@ on:
-      skip_stage_health_check:
+      skip_pr_test_health_check:
@@ -42,7 +42,7 @@ env:
-  SKIP_STAGE_HEALTH_CHECK: ${{ inputs.skip_stage_health_check == 'true' }}
+  SKIP_PR_TEST_HEALTH_CHECK: ${{ inputs.skip_pr_test_health_check == 'true' }}
@@ -90,7 +90,7 @@ jobs:
diff -- test/registered/bench_fn/test_bench_serving_reasoning_stream.py
@@ -24,7 +24,7 @@
-register_cpu_ci(est_time=10, suite="stage-a-test-cpu")
+register_cpu_ci(est_time=10, suite="base-a-test-cpu")
diff -- test/registered/function_call/test_kimik2_detector.py
@@ -11,7 +11,7 @@
-register_cpu_ci(5, "stage-a-test-cpu")
+register_cpu_ci(5, "base-a-test-cpu")
diff -- test/registered/layers/mamba/test_causal_conv1d.py
@@ -2,7 +2,7 @@
```

- 已读文件:
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +7/-7
  - tests: `test/registered/bench_fn/test_bench_serving_reasoning_stream.py` modified +1/-1; `test/registered/function_call/test_kimik2_detector.py` modified +1/-1; `test/registered/layers/mamba/test_causal_conv1d.py` modified +1/-1; `test/registered/layers/mamba/test_mamba2_mixer.py` modified +1/-1; `test/registered/layers/mamba/test_mamba_ssm.py` modified +1/-1; `test/registered/layers/mamba/test_mamba_ssm_ssd.py` modified +1/-1
- 验证与风险: diff 自带测试面 `python/sglang/jit_kernel/tests/deepseek_v4/test_c128_v2.py`, `python/sglang/jit_kernel/tests/deepseek_v4/test_c4_v2.py`, `python/sglang/jit_kernel/tests/test_activation.py`, `python/sglang/jit_kernel/tests/test_add_constant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #25684 - [CI] Enable weight prefetch for 8-gpu-h200 basic tests

- 链接: https://github.com/sgl-project/sglang/pull/25684
- 状态/时间: merged / 2026-05-18
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+4/-2，可读 patch 34 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Enable weight prefetch for 8-gpu-h200 basic tests」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `test/registered/8-gpu-models/test_minimax_m25_basic.py`, `test/registered/radix_cache/test_unified_radix_cache_kl_hicache.py`；技术摘要: 覆盖「[CI] Enable weight prefetch for 8-gpu-h200 basic tests」；主要实现面是 `test/registered/8-gpu-models/test_minimax_m25_basic.py`, `test/registered/radix_cache/test_unified_radix_cache_kl_hicache.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_minimax_m25_basic.py` modified +2/-1 (3 lines); hunks: -14,7 +14,7; -36,6 +36,7 @@ def setUpClass(cls):; symbols: setUpClass，涉及 `setUpClass`；`test/registered/radix_cache/test_unified_radix_cache_kl_hicache.py` modified +2/-1 (3 lines); hunks: -24,7 +24,7; -72,6 +72,7 @@ def setUpClass(cls):; symbols: TestUnifiedMambaHiCache, setUpClass，涉及 `TestUnifiedMambaHiCache, setUpClass`。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_minimax_m25_basic.py` modified +2/-1 (3 lines); hunks: -14,7 +14,7; -36,6 +36,7 @@ def setUpClass(cls):; symbols: setUpClass
  - `test/registered/radix_cache/test_unified_radix_cache_kl_hicache.py` modified +2/-1 (3 lines); hunks: -24,7 +24,7; -72,6 +72,7 @@ def setUpClass(cls):; symbols: TestUnifiedMambaHiCache, setUpClass
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_minimax_m25_basic.py
@@ -14,7 +14,7 @@
-register_cuda_ci(est_time=290, stage="base-c", runner_config="8-gpu-h200")
+register_cuda_ci(est_time=250, stage="base-c", runner_config="8-gpu-h200")
@@ -36,6 +36,7 @@ def setUpClass(cls):
+            "--weight-loader-prefetch-checkpoints",
diff -- test/registered/radix_cache/test_unified_radix_cache_kl_hicache.py
@@ -24,7 +24,7 @@
-register_cuda_ci(est_time=768, stage="base-c", runner_config="8-gpu-h200")
+register_cuda_ci(est_time=745, stage="base-c", runner_config="8-gpu-h200")
@@ -72,6 +72,7 @@ def setUpClass(cls):
+                "--weight-loader-prefetch-checkpoints",
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_minimax_m25_basic.py` modified +2/-1; `test/registered/radix_cache/test_unified_radix_cache_kl_hicache.py` modified +2/-1
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_minimax_m25_basic.py`, `test/registered/radix_cache/test_unified_radix_cache_kl_hicache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #25061 - Fix MiniMax-M2.7 on CPU

- 链接: https://github.com/sgl-project/sglang/pull/25061
- 状态/时间: merged / 2026-05-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `714fdd972342`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+50/-6，可读 patch 138 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix MiniMax-M2.7 on CPU」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「Fix MiniMax-M2.7 on CPU」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +27/-0 (27 lines); hunks: -78,6 +78,7; -89,8 +90,10; symbols: weight_loader, __init__, _forward_fused, _forward_cpu，涉及 `weight_loader, __init__, _forward_fused`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +27/-0 (27 lines); hunks: -78,6 +78,7; -89,8 +90,10; symbols: weight_loader, __init__, _forward_fused, _forward_cpu
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -78,6 +78,7 @@
+    narrow_padded_param_and_loaded_weight,
@@ -89,8 +90,10 @@
+    cpu_has_amx_support,
+    is_cpu,
@@ -100,6 +103,8 @@
+_is_cpu = is_cpu()
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +27/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/moe/topk.py`, `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26610 - test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit)

- 链接: https://github.com/sgl-project/sglang/pull/26610
- 状态/时间: merged / 2026-05-28
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 26 个文件，+611/-816，可读 patch 1566 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit)」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`, `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py`；技术摘要: 覆盖「test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit)」；主要实现面是 `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`, `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py` removed +0/-212 (212 lines); hunks: -1,212 +0,0; symbols: TestDeepseekV32FP4DPSpecV2, setUpClass, tearDownClass, test_a_gsm8k，涉及 `TestDeepseekV32FP4DPSpecV2, setUpClass, tearDownClass`；`python/sglang/test/kits/unified_radix_cache_kit.py` renamed +1/-133 (134 lines); hunks: -1,25 +1,12; -28,18 +15,8 @@ def _random_suffixes(n, length, seed):; symbols: _random_suffixes, UnifiedRadixTreeTestMixin, test_multiturn_decode_cache_hit_branching, TestUnifiedFullRadixCache，涉及 `_random_suffixes, UnifiedRadixTreeTestMixin, test_multiturn_decode_cache_hit_branching`；`test/registered/models_e2e/test_step3p5_flash_chain_mtp.py` renamed +33/-78 (111 lines); hunks: -1,28 +1,20; -31,75 +23,38 @@ class TestStep3p5FlashChainMTP(CustomTestCase):; symbols: TestStep3p5FlashChainMTP, setUpClass, tearDownClass，涉及 `TestStep3p5FlashChainMTP, setUpClass, tearDownClass`；`test/registered/8-gpu-models/test_deepseek_v3_mtp.py` removed +0/-110 (110 lines); hunks: -1,110 +0,0; symbols: TestDeepseekV3MTP, setUpClass, tearDownClass, test_a_gsm8k，涉及 `TestDeepseekV3MTP, setUpClass, tearDownClass`。
- 代码 diff 细节:
  - `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py` removed +0/-212 (212 lines); hunks: -1,212 +0,0; symbols: TestDeepseekV32FP4DPSpecV2, setUpClass, tearDownClass, test_a_gsm8k
  - `python/sglang/test/kits/unified_radix_cache_kit.py` renamed +1/-133 (134 lines); hunks: -1,25 +1,12; -28,18 +15,8 @@ def _random_suffixes(n, length, seed):; symbols: _random_suffixes, UnifiedRadixTreeTestMixin, test_multiturn_decode_cache_hit_branching, TestUnifiedFullRadixCache
  - `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py` renamed +33/-78 (111 lines); hunks: -1,28 +1,20; -31,75 +23,38 @@ class TestStep3p5FlashChainMTP(CustomTestCase):; symbols: TestStep3p5FlashChainMTP, setUpClass, tearDownClass
  - `test/registered/8-gpu-models/test_deepseek_v3_mtp.py` removed +0/-110 (110 lines); hunks: -1,110 +0,0; symbols: TestDeepseekV3MTP, setUpClass, tearDownClass, test_a_gsm8k
  - `test/registered/4-gpu-models/test_qwen35_models.py` removed +0/-105 (105 lines); hunks: -1,105 +0,0; symbols: TestQwen35FP4MTPV2, setUpClass, tearDownClass, test_gsm8k
- 关键代码摘录:

```diff
diff -- test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py
@@ -1,212 +0,0 @@
-import unittest
-from types import SimpleNamespace
-import requests
-from sglang.srt.utils import kill_process_tree
-from sglang.test.ci.ci_register import register_cuda_ci
-from sglang.test.run_eval import run_eval
diff -- python/sglang/test/kits/unified_radix_cache_kit.py
@@ -1,25 +1,12 @@
-import unittest
-from sglang.srt.utils import kill_process_tree
-from sglang.test.ci.ci_register import register_cuda_ci
-    get_input_ids,
-    make_mamba_decode_assert,
-    make_mamba_prefill_assert,
diff -- test/registered/models_e2e/test_step3p5_flash_chain_mtp.py
@@ -1,28 +1,20 @@
```

- 已读文件:
  - tests: `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py` removed +0/-212; `python/sglang/test/kits/unified_radix_cache_kit.py` renamed +1/-133; `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py` renamed +33/-78; `test/registered/8-gpu-models/test_deepseek_v3_mtp.py` removed +0/-110; `test/registered/4-gpu-models/test_qwen35_models.py` removed +0/-105; `test/registered/quant/test_deepseek_v3_fp4_4gpu.py` removed +0/-80
- 验证与风险: diff 自带测试面 `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/manual/core/test_dsv4_hicache_swa_translation_cache.py`, `test/registered/4-gpu-models/test_qwen35_models.py`, `test/registered/8-gpu-models/test_deepseek_v3_mtp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #26673 - [refactor] remove unused op_mlp

- 链接: https://github.com/sgl-project/sglang/pull/26673
- 状态/时间: merged / 2026-05-29
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+0/-53，可读 patch 95 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[refactor] remove unused op_mlp」；模型线: MiniMax M2/M3 Series；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/models/glm4_moe_lite.py`；技术摘要: 覆盖「[refactor] remove unused op_mlp」；主要实现面是 `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/models/glm4_moe_lite.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/deepseek_v2.py` modified +0/-13 (13 lines); hunks: -2114,19 +2114,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer，涉及 `op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer`；`python/sglang/srt/models/glm4_moe.py` modified +0/-13 (13 lines); hunks: -1017,19 +1017,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer，涉及 `op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer`；`python/sglang/srt/models/glm4_moe_lite.py` modified +0/-13 (13 lines); hunks: -737,19 +737,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer，涉及 `op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer`；`python/sglang/srt/models/minimax_m2.py` modified +0/-6 (6 lines); hunks: -1069,12 +1069,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer，涉及 `op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v2.py` modified +0/-13 (13 lines); hunks: -2114,19 +2114,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
  - `python/sglang/srt/models/glm4_moe.py` modified +0/-13 (13 lines); hunks: -1017,19 +1017,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
  - `python/sglang/srt/models/glm4_moe_lite.py` modified +0/-13 (13 lines); hunks: -737,19 +737,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
  - `python/sglang/srt/models/minimax_m2.py` modified +0/-6 (6 lines); hunks: -1069,12 +1069,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
  - `python/sglang/srt/models/mimo_v2.py` modified +0/-4 (4 lines); hunks: -808,10 +808,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -2114,19 +2114,6 @@ def op_comm_prepare_mlp(self, state):
-    def op_mlp(self, state):
-        hidden_states = state.pop("hidden_states_mlp_input")
-        if not (
-            enable_moe_dense_fully_dp()
-            and (not self.is_layer_sparse)
-            and hidden_states.shape[0] == 0
diff -- python/sglang/srt/models/glm4_moe.py
@@ -1017,19 +1017,6 @@ def op_comm_prepare_mlp(self, state):
-    def op_mlp(self, state):
-        hidden_states = state.pop("hidden_states_mlp_input")
-        if not (
-            enable_moe_dense_fully_dp()
-            and (not self.is_layer_sparse)
-            and hidden_states.shape[0] == 0
diff -- python/sglang/srt/models/glm4_moe_lite.py
@@ -737,19 +737,6 @@ def op_comm_prepare_mlp(self, state):
```

- 已读文件:
  - runtime: `python/sglang/srt/models/deepseek_v2.py` modified +0/-13; `python/sglang/srt/models/glm4_moe.py` modified +0/-13; `python/sglang/srt/models/glm4_moe_lite.py` modified +0/-13; `python/sglang/srt/models/minimax_m2.py` modified +0/-6; `python/sglang/srt/models/mimo_v2.py` modified +0/-4; `python/sglang/srt/models/qwen3_moe.py` modified +0/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/models/glm4_moe_lite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26714 - fix test cases failed in nightly pipeline

- 链接: https://github.com/sgl-project/sglang/pull/26714
- 状态/时间: merged / 2026-06-01
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+7/-0，可读 patch 21 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「fix test cases failed in nightly pipeline」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/entrypoints/engine.py`, `test/registered/ascend/llm_models/test_ascend_minimax_m2.py`；技术摘要: 覆盖「fix test cases failed in nightly pipeline」；主要实现面是 `python/sglang/srt/entrypoints/engine.py`, `test/registered/ascend/llm_models/test_ascend_minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/entrypoints/engine.py` modified +6/-0 (6 lines); hunks: -888,6 +888,12 @@ def shutdown(self):; symbols: shutdown, __enter__，涉及 `shutdown, __enter__`；`test/registered/ascend/llm_models/test_ascend_minimax_m2.py` modified +1/-0 (1 lines); hunks: -37,6 +37,7 @@ class TestMiniMaxM2(GSM8KAscendMixin, CustomTestCase):; symbols: TestMiniMaxM2，涉及 `TestMiniMaxM2`。
- 代码 diff 细节:
  - `python/sglang/srt/entrypoints/engine.py` modified +6/-0 (6 lines); hunks: -888,6 +888,12 @@ def shutdown(self):; symbols: shutdown, __enter__
  - `test/registered/ascend/llm_models/test_ascend_minimax_m2.py` modified +1/-0 (1 lines); hunks: -37,6 +37,7 @@ class TestMiniMaxM2(GSM8KAscendMixin, CustomTestCase):; symbols: TestMiniMaxM2
- 关键代码摘录:

```diff
diff -- python/sglang/srt/entrypoints/engine.py
@@ -888,6 +888,12 @@ def shutdown(self):
+        send_to_rpc = getattr(self, "send_to_rpc", None)
+        if send_to_rpc is not None:
+            send_to_rpc.close(linger=0)
+            self.send_to_rpc = None
diff -- test/registered/ascend/llm_models/test_ascend_minimax_m2.py
@@ -37,6 +37,7 @@ class TestMiniMaxM2(GSM8KAscendMixin, CustomTestCase):
+    timeout_for_server_launch = 1800
```

- 已读文件:
  - runtime: `python/sglang/srt/entrypoints/engine.py` modified +6/-0
  - tests: `test/registered/ascend/llm_models/test_ascend_minimax_m2.py` modified +1/-0
- 验证与风险: diff 自带测试面 `test/registered/ascend/llm_models/test_ascend_minimax_m2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #25813 - docs(cookbook): port popular model usage guides into cookbook pages

- 链接: https://github.com/sgl-project/sglang/pull/25813
- 状态/时间: merged / 2026-06-02
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 47 个文件，+1262/-2154，可读 patch 4187 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): port popular model usage guides into cookbook pages」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `docs_new/docs/basic_usage/deepseek_v32.mdx`, `docs_new/docs/basic_usage/deepseek_v3.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx`；技术摘要: 覆盖「docs(cookbook): port popular model usage guides into cookbook pages」；主要实现面是 `docs_new/docs/basic_usage/deepseek_v32.mdx`, `docs_new/docs/basic_usage/deepseek_v3.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/docs/basic_usage/deepseek_v32.mdx` removed +0/-601 (601 lines); hunks: -1,601 +0,0；`docs_new/docs/basic_usage/deepseek_v3.mdx` removed +0/-375 (375 lines); hunks: -1,375 +0,0；`docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` modified +244/-3 (247 lines); hunks: -24,6 +24,27 @@ SGLang offers multiple installation methods. You can choose t...; -37,7 +58,18 @@ import { DeepSeekV32Deployment } from "/src/snippets/autoregr...；`docs_new/cookbook/autoregressive/GLM/GLM-4.6V.mdx` modified +156/-26 (182 lines); hunks: -10,7 +10,7 @@ GLM-4.6V series model includes two versions: GLM-4.6V (106B),...; -70,14 +70,56 @@ import { GLM46VDeployment } from "/src/snippets/autoregressi...; symbols: image_to_base64，涉及 `image_to_base64`。
- 代码 diff 细节:
  - `docs_new/docs/basic_usage/deepseek_v32.mdx` removed +0/-601 (601 lines); hunks: -1,601 +0,0
  - `docs_new/docs/basic_usage/deepseek_v3.mdx` removed +0/-375 (375 lines); hunks: -1,375 +0,0
  - `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` modified +244/-3 (247 lines); hunks: -24,6 +24,27 @@ SGLang offers multiple installation methods. You can choose t...; -37,7 +58,18 @@ import { DeepSeekV32Deployment } from "/src/snippets/autoregr...
  - `docs_new/cookbook/autoregressive/GLM/GLM-4.6V.mdx` modified +156/-26 (182 lines); hunks: -10,7 +10,7 @@ GLM-4.6V series model includes two versions: GLM-4.6V (106B),...; -70,14 +70,56 @@ import { GLM46VDeployment } from "/src/snippets/autoregressi...; symbols: image_to_base64
  - `docs_new/docs/basic_usage/gpt_oss.mdx` removed +0/-181 (181 lines); hunks: -1,181 +0,0
- 关键代码摘录:

```diff
diff -- docs_new/docs/basic_usage/deepseek_v32.mdx
@@ -1,601 +0,0 @@
-title: "DeepSeek V3.2/GLM-5 Usage"
-metatags:
-    description: "Deploy DeepSeek V3.2/GLM-5 with SGLang: DeepSeek Sparse Attention (DSA), long-context optimization, MTP speculative decoding, function calling. Supports H200, B2
-DeepSeek-V3.2 model family equips DeepSeek-V3.1-Terminus with DeepSeek Sparse Attention (DSA) through continued training. With DSA, a fine-grained sparse attention mechanism power
-Note: This document is originally written for the usage of [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) model. The usage of [DeepSeek-V3.2](https://hu
-## Installation
diff -- docs_new/docs/basic_usage/deepseek_v3.mdx
@@ -1,375 +0,0 @@
-title: "DeepSeek V3/V3.1/R1 Usage"
-metatags:
-    description: "Deploy DeepSeek V3/R1 with SGLang: MLA optimization, FP8 quantization, multi-node TP, DP attention, MTP speculative decoding. Supports H200, B200, MI300X, A100."
-SGLang provides many optimizations specifically designed for the DeepSeek models, making it the inference engine recommended by the official [DeepSeek team](https://github.com/dee
-This document outlines current optimizations for DeepSeek.
-For an overview of the implemented features see the completed [Roadmap](https://github.com/sgl-project/sglang/issues/2591).
diff -- docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx
@@ -24,6 +24,27 @@ SGLang offers multiple installation methods. You can choose the most suitable in
```

- 已读文件:
  - docs: `docs_new/docs/basic_usage/deepseek_v32.mdx` removed +0/-601; `docs_new/docs/basic_usage/deepseek_v3.mdx` removed +0/-375; `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` modified +244/-3; `docs_new/cookbook/autoregressive/GLM/GLM-4.6V.mdx` modified +156/-26; `docs_new/docs/basic_usage/gpt_oss.mdx` removed +0/-181; `docs_new/docs/basic_usage/glmv.mdx` removed +0/-139
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR-2.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-R1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #27001 - [AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests

- 链接: https://github.com/sgl-project/sglang/pull/27001
- 状态/时间: merged / 2026-06-03
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 27 个文件，+11/-471，可读 patch 936 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py`；技术摘要: 覆盖「[AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests」；主要实现面是 `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py` modified +1/-45 (46 lines); hunks: -2,19 +2,10; -60,26 +51,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4PerfMI35x, setUpClass，涉及 `generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4PerfMI35x`；`test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4ArFusionPerfMI35x, setUpClass，涉及 `generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4ArFusionPerfMI35x`；`test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4KvFp8PerfMI35x, setUpClass，涉及 `generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4KvFp8PerfMI35x`；`test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py` modified +1/-35 (36 lines); hunks: -8,11 +8,6; -41,21 +36,6; symbols: get_model_path, ModelConfig, get_display_name, get_mxfp4_models，涉及 `get_model_path, ModelConfig, get_display_name`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py` modified +1/-45 (46 lines); hunks: -2,19 +2,10; -60,26 +51,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4PerfMI35x, setUpClass
  - `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4ArFusionPerfMI35x, setUpClass
  - `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4KvFp8PerfMI35x, setUpClass
  - `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py` modified +1/-35 (36 lines); hunks: -8,11 +8,6; -41,21 +36,6; symbols: get_model_path, ModelConfig, get_display_name, get_mxfp4_models
  - `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_eval_mi35x.py` modified +1/-35 (36 lines); hunks: -8,11 +8,6; -39,21 +34,6; symbols: get_model_path, ModelConfig, get_display_name, get_mxfp4_models
- 关键代码摘录:

```diff
diff -- test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py
@@ -2,19 +2,10 @@
-The model path can be configured via DEEPSEEK_R1_MXFP4_MODEL_PATH environment variable.
-Example usage:
-    DEEPSEEK_R1_MXFP4_MODEL_PATH=/data2/models/amd-DeepSeek-R1-MXFP4-Preview python -m pytest test_deepseek_r1_mxfp4_perf_mi35x.py -v
-# Set HF cache to /data2/models/ for MI35x so HF models download there
-os.environ.setdefault("HF_HOME", "/data2/models/huggingface")
-os.environ.setdefault("HF_HUB_CACHE", "/data2/models/huggingface/hub")
diff -- test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py
@@ -3,19 +3,10 @@
-The model path can be configured via DEEPSEEK_R1_MXFP4_MODEL_PATH environment variable.
-Example usage:
-    DEEPSEEK_R1_MXFP4_MODEL_PATH=/data2/models/amd-DeepSeek-R1-MXFP4-Preview python -m pytest test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py -v
-# Set HF cache to /data2/models/ for MI35x so HF models download there
-os.environ.setdefault("HF_HOME", "/data2/models/huggingface")
-os.environ.setdefault("HF_HUB_CACHE", "/data2/models/huggingface/hub")
diff -- test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py
@@ -3,19 +3,10 @@
```

- 已读文件:
  - tests: `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py` modified +1/-45; `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py` modified +1/-43; `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` modified +1/-43; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py` modified +1/-35; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_eval_mi35x.py` modified +1/-35; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_kv_fp8_eval_mi35x.py` modified +1/-35
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_deepseek_r1_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_kv_fp8_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #27126 - [AMD] Add MiniMax-M2.5 TP=4 nightly accuracy test for MI355X

- 链接: https://github.com/sgl-project/sglang/pull/27126
- 状态/时间: merged / 2026-06-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_minimax_m25_tp4_eval_mi35x.py`；关联提交 `6dcd78a37ff8`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+339/-0，可读 patch 382 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Add MiniMax-M2.5 TP=4 nightly accuracy test for MI355X」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `test/registered/amd/accuracy/mi35x/test_minimax_m25_tp4_eval_mi35x.py`；技术摘要: 覆盖「[AMD] Add MiniMax-M2.5 TP=4 nightly accuracy test for MI355X」；主要实现面是 `test/registered/amd/accuracy/mi35x/test_minimax_m25_tp4_eval_mi35x.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/accuracy/mi35x/test_minimax_m25_tp4_eval_mi35x.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: ModelConfig, __post_init__, get_display_name, get_one_example，涉及 `ModelConfig, __post_init__, get_display_name`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_minimax_m25_tp4_eval_mi35x.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: ModelConfig, __post_init__, get_display_name, get_one_example
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_minimax_m25_tp4_eval_mi35x.py
@@ -0,0 +1,255 @@
+"""MI35x MiniMax-M2.5 GSM8K Completion Evaluation Test (4-GPU, TP=4)
+Tests MiniMax-M2.5 with TP=4 + EP=1 configuration using few-shot completion
+benchmark on MI35x. This configuration uses unified attention with FP8 KV cache.
+Registry: nightly-amd-4-gpu-mi35x-minimax-m25-tp4 suite
+"""
+import os
```

- 已读文件:
  - tests: `test/registered/amd/accuracy/mi35x/test_minimax_m25_tp4_eval_mi35x.py` added +255/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_minimax_m25_tp4_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #27248 - [Doc][CPU]Update Cookbook with Xeon support info

- 链接: https://github.com/sgl-project/sglang/pull/27248
- 状态/时间: merged / 2026-06-06
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 26 个文件，+443/-121，可读 patch 1524 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Doc][CPU]Update Cookbook with Xeon support info」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx`；技术摘要: 覆盖「[Doc][CPU]Update Cookbook with Xeon support info」；主要实现面是 `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx` modified +65/-20 (85 lines); hunks: -10,26 +10,36 @@ export const DeepSeekV3Deployment = () => {; -57,8 +67,11 @@ export const DeepSeekV3Deployment = () => {；`docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx` modified +50/-15 (65 lines); hunks: -9,15 +9,17 @@ export const DeepSeekV31Deployment = () => {; -26,9 +28,9 @@ export const DeepSeekV31Deployment = () => {；`docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx` modified +49/-7 (56 lines); hunks: -10,21 +10,32 @@ export const DeepSeekR1BasicDeployment = () => {; -35,9 +46,9 @@ export const DeepSeekR1BasicDeployment = () => {；`docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +33/-18 (51 lines); hunks: -64,7 +64,8 @@ export const Qwen35Deployment = () => {; -74,12 +75,13 @@ export const Qwen35Deployment = () => {。
- 代码 diff 细节:
  - `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx` modified +65/-20 (85 lines); hunks: -10,26 +10,36 @@ export const DeepSeekV3Deployment = () => {; -57,8 +67,11 @@ export const DeepSeekV3Deployment = () => {
  - `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx` modified +50/-15 (65 lines); hunks: -9,15 +9,17 @@ export const DeepSeekV31Deployment = () => {; -26,9 +28,9 @@ export const DeepSeekV31Deployment = () => {
  - `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx` modified +49/-7 (56 lines); hunks: -10,21 +10,32 @@ export const DeepSeekR1BasicDeployment = () => {; -35,9 +46,9 @@ export const DeepSeekR1BasicDeployment = () => {
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +33/-18 (51 lines); hunks: -64,7 +64,8 @@ export const Qwen35Deployment = () => {; -74,12 +75,13 @@ export const Qwen35Deployment = () => {
  - `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` modified +31/-10 (41 lines); hunks: -13,7 +13,8 @@ export const Hunyuan3PreviewDeployment = () => {; -35,18 +36,22 @@ export const Hunyuan3PreviewDeployment = () => {
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx
@@ -10,26 +10,36 @@ export const DeepSeekV3Deployment = () => {
-        { id: 'mi355x', label: 'MI355X', default: false }
+        { id: 'mi355x', label: 'MI355X', default: false },
+        { id: 'xeon', label: 'XEON', default: false }
-      items: [
-        { id: 'fp8', label: 'FP8', default: true },
-        { id: 'fp4', label: 'FP4', default: false }
diff -- docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx
@@ -9,15 +9,17 @@ export const DeepSeekV31Deployment = () => {
-        { id: 'mi355x', label: 'MI355X', default: false }
+        { id: 'mi355x', label: 'MI355X', default: false },
+        { id: 'xeon', label: 'XEON', default: false }
-        { id: 'v31terminus', label: 'DeepSeek-V3.1-Terminus', default: false }
+        { id: 'v31terminus', label: 'DeepSeek-V3.1-Terminus', default: false },
+        { id: 'v31terminusint8', label: 'DeepSeek-V3.1-Terminus-Channel-int8', default: false, xeonOnly: true }
diff -- docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx
@@ -10,21 +10,32 @@ export const DeepSeekR1BasicDeployment = () => {
```

- 已读文件:
  - docs: `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx` modified +65/-20; `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx` modified +50/-15; `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx` modified +49/-7; `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +33/-18; `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` modified +31/-10; `docs_new/src/snippets/autoregressive/deepseek-ocr-deployment.jsx` modified +29/-9
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR-2.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-R1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #22300 - [NVIDIA] Fix FP8 gemm performance with fp16 models (MInimax-M2.5)

- 链接: https://github.com/sgl-project/sglang/pull/22300
- 状态/时间: merged / 2026-06-07
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+42/-6，可读 patch 77 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NVIDIA] Fix FP8 gemm performance with fp16 models (MInimax-M2.5)」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/layers/quantization/fp8_utils.py`, `python/sglang/srt/layers/quantization/fp8.py`, `python/sglang/srt/model_loader/utils.py`；技术摘要: 覆盖「[NVIDIA] Fix FP8 gemm performance with fp16 models (MInimax-M2.5)」；主要实现面是 `python/sglang/srt/layers/quantization/fp8_utils.py`, `python/sglang/srt/layers/quantization/fp8.py`, `python/sglang/srt/model_loader/utils.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/quantization/fp8_utils.py` modified +5/-2 (7 lines); hunks: -496,8 +496,11 @@ def flashinfer_gemm_w8a8_block_fp8_linear_with_fallback(; symbols: flashinfer_gemm_w8a8_block_fp8_linear_with_fallback，涉及 `flashinfer_gemm_w8a8_block_fp8_linear_with_fallback`；`python/sglang/srt/layers/quantization/fp8.py` modified +5/-0 (5 lines); hunks: -534,11 +534,16 @@ def process_weights_after_loading_block_quant(self, layer:...; symbols: process_weights_after_loading_block_quant，涉及 `process_weights_after_loading_block_quant`；`python/sglang/srt/model_loader/utils.py` modified +32/-4 (36 lines); hunks: -249,13 +249,41 @@ def get_architecture_class_name(model_config: ModelConfig)...; symbols: get_architecture_class_name, should_deepgemm_weight_requant_ue8m0, post_load_weights, should_async_load，涉及 `get_architecture_class_name, should_deepgemm_weight_requant_ue8m0, post_load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/quantization/fp8_utils.py` modified +5/-2 (7 lines); hunks: -496,8 +496,11 @@ def flashinfer_gemm_w8a8_block_fp8_linear_with_fallback(; symbols: flashinfer_gemm_w8a8_block_fp8_linear_with_fallback
  - `python/sglang/srt/layers/quantization/fp8.py` modified +5/-0 (5 lines); hunks: -534,11 +534,16 @@ def process_weights_after_loading_block_quant(self, layer:...; symbols: process_weights_after_loading_block_quant
  - `python/sglang/srt/model_loader/utils.py` modified +32/-4 (36 lines); hunks: -249,13 +249,41 @@ def get_architecture_class_name(model_config: ModelConfig)...; symbols: get_architecture_class_name, should_deepgemm_weight_requant_ue8m0, post_load_weights, should_async_load
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/quantization/fp8_utils.py
@@ -496,8 +496,11 @@ def flashinfer_gemm_w8a8_block_fp8_linear_with_fallback(
-    # TRTLLM backend requires K dimension >= 256.
-    if backend == "trtllm" and input_2d.shape[1] < 256:
+    # TRTLLM backend requires K >= 256 and weight scales in UE8M0/R128c4
+    # packed format. Fall back to triton when scales are plain float32.
+    if backend == "trtllm" and (
+        input_2d.shape[1] < 256 or not getattr(weight_scale, "format_ue8m0", False)
diff -- python/sglang/srt/layers/quantization/fp8.py
@@ -534,11 +534,16 @@ def process_weights_after_loading_block_quant(self, layer: Module) -> None:
+            # Only requantize to UE8M0 if DeepGEMM can actually run
+            # this layer. If the dtype or shape is unsupported, the GEMM
+            # falls back to triton at runtime, which needs float32 scales.
+                    output_dtype=getattr(layer, "orig_dtype", None),
+                    weight_shape=layer.weight.shape,
diff -- python/sglang/srt/model_loader/utils.py
@@ -249,13 +249,41 @@ def get_architecture_class_name(model_config: ModelConfig) -> str:
-def should_deepgemm_weight_requant_ue8m0(weight_block_size):
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/quantization/fp8_utils.py` modified +5/-2; `python/sglang/srt/layers/quantization/fp8.py` modified +5/-0; `python/sglang/srt/model_loader/utils.py` modified +32/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/quantization/fp8.py`, `python/sglang/srt/layers/quantization/fp8_utils.py`, `python/sglang/srt/model_loader/utils.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19468 - fix[minimax]: support deepep with minimax models

- 链接: https://github.com/sgl-project/sglang/pull/19468
- 状态/时间: closed / 2026-06-09
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+10/-2，可读补丁 35 行。

- `python/sglang/srt/server_args.py` modified +6/-0 (6 lines); hunks: -2117,6 +2117,12 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments
- `docker/Dockerfile` modified +2/-1 (3 lines); hunks: -9,7 +9,8 @@ ARG HOPPER_SBO=0
- `scripts/ci/cuda/ci_install_deepep.sh` modified +2/-1 (3 lines); hunks: -88,9 +88,10 @@ if [ "$GRACE_BLACKWELL" = "1" ]; then

```diff
diff -- python/sglang/srt/server_args.py
@@ -2117,6 +2117,12 @@ def _handle_model_specific_adjustments(self):
+        elif model_arch in ["MiniMaxM2ForCausalLM"]:
+            if self.moe_a2a_backend == "deepep":
+                # When using DeepEP, we need to make sure activation dtype is bf16 and not float16
+                # otherwise DeepEP will error due to activation dtype mismatch.
+                self.dtype = "bfloat16"
diff -- docker/Dockerfile
@@ -9,7 +9,8 @@ ARG HOPPER_SBO=0
-ARG DEEPEP_COMMIT=9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee
+# https://github.com/deepseek-ai/DeepEP/pull/458
+ARG DEEPEP_COMMIT=73b6ea4a439ba03a695563f9fd242c8e4b02b37c
diff -- scripts/ci/cuda/ci_install_deepep.sh
@@ -88,9 +88,10 @@ if [ "$GRACE_BLACKWELL" = "1" ]; then
+    DEEPEP_COMMIT=73b6ea4a439ba03a695563f9fd242c8e4b02b37c
-    git checkout 9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee && \
+    git checkout ${DEEPEP_COMMIT} && \
```

### PR #23906 - [Refactor] Cuda Graph Runner/Backend Refactor

- 链接: https://github.com/sgl-project/sglang/pull/23906
- 状态/时间: merged / 2026-06-10
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 160 个文件，+5197/-3068，可读 patch 12233 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Refactor] Cuda Graph Runner/Backend Refactor」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`；技术摘要: 覆盖「[Refactor] Cuda Graph Runner/Backend Refactor」；主要实现面是 `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` removed +0/-860 (860 lines); hunks: -1,860 +0,0; symbols: freeze_gc, _to_torch, patch_model, get_global_graph_memory_pool，涉及 `freeze_gc, _to_torch, patch_model`；`python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` added +846/-0 (846 lines); hunks: -0,0 +1,846; symbols: PrefillCudaGraphRunner, __init__, _is_mamba_track_enabled, _cache_loc_dtype，涉及 `PrefillCudaGraphRunner, __init__, _is_mamba_track_enabled`；`python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` renamed +294/-463 (757 lines); hunks: -1,4 +1,4; -11,33 +11,36; symbols: _make_graph_key, build_replay_fb_view, _allocate_decode_buffers, get_is_capture_mode，涉及 `_make_graph_key, build_replay_fb_view, _allocate_decode_buffers`；`python/sglang/srt/model_executor/breakable_cuda_graph_runner.py` removed +0/-541 (541 lines); hunks: -1,541 +0,0; symbols: BreakableCudaGraphRunner, __init__, _has_inactive_dp_rank, _init_buffers，涉及 `BreakableCudaGraphRunner, __init__, _has_inactive_dp_rank`。
- 代码 diff 细节:
  - `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` removed +0/-860 (860 lines); hunks: -1,860 +0,0; symbols: freeze_gc, _to_torch, patch_model, get_global_graph_memory_pool
  - `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` added +846/-0 (846 lines); hunks: -0,0 +1,846; symbols: PrefillCudaGraphRunner, __init__, _is_mamba_track_enabled, _cache_loc_dtype
  - `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` renamed +294/-463 (757 lines); hunks: -1,4 +1,4; -11,33 +11,36; symbols: _make_graph_key, build_replay_fb_view, _allocate_decode_buffers, get_is_capture_mode
  - `python/sglang/srt/model_executor/breakable_cuda_graph_runner.py` removed +0/-541 (541 lines); hunks: -1,541 +0,0; symbols: BreakableCudaGraphRunner, __init__, _has_inactive_dp_rank, _init_buffers
  - `python/sglang/srt/model_executor/runner_utils/buffers.py` added +442/-0 (442 lines); hunks: -0,0 +1,442; symbols: _grouped_foreach_copy_, foreach_copy, DecodeInputBuffers, create
- 关键代码摘录:

```diff
diff -- python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py
@@ -1,860 +0,0 @@
-# Copyright 2023-2024 SGLang Team
-# Licensed under the Apache License, Version 2.0 (the "License");
-# you may not use this file except in compliance with the License.
-# You may obtain a copy of the License at
-#
-#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py
@@ -0,0 +1,846 @@
+# Copyright 2023-2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py
@@ -1,4 +1,4 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` removed +0/-860; `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` added +846/-0; `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` renamed +294/-463; `python/sglang/srt/model_executor/breakable_cuda_graph_runner.py` removed +0/-541; `python/sglang/srt/model_executor/runner_utils/buffers.py` added +442/-0; `python/sglang/srt/model_executor/runner_backend/tc_piecewise_cuda_graph_backend.py` added +225/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/doc_patch.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dense_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsa_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #24465 - [NVIDIA] Update Minimax-M2.5,M2.7 docs with flags for performance

- 链接: https://github.com/sgl-project/sglang/pull/24465
- 状态/时间: merged / 2026-06-11
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+62/-3，可读 patch 116 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NVIDIA] Update Minimax-M2.5,M2.7 docs with flags for performance」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/autoregressive/minimax-m27-deployment.jsx`, `docs_new/src/snippets/autoregressive/minimax-m25-deployment.jsx`, `docs_new/docs/references/environment_variables.mdx`；技术摘要: 覆盖「[NVIDIA] Update Minimax-M2.5,M2.7 docs with flags for performance」；主要实现面是 `docs_new/src/snippets/autoregressive/minimax-m27-deployment.jsx`, `docs_new/src/snippets/autoregressive/minimax-m25-deployment.jsx`, `docs_new/docs/references/environment_variables.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/autoregressive/minimax-m27-deployment.jsx` modified +41/-3 (44 lines); hunks: -38,6 +38,19 @@ export const MiniMaxM27Deployment = () => {; -115,7 +128,7 @@ export const MiniMaxM27Deployment = () => {；`docs_new/src/snippets/autoregressive/minimax-m25-deployment.jsx` modified +16/-0 (16 lines); hunks: -72,7 +72,13 @@ export const MiniMaxM25Deployment = () => {; -102,6 +108,16 @@ export const MiniMaxM25Deployment = () => {；`docs_new/docs/references/environment_variables.mdx` modified +5/-0 (5 lines); hunks: -540,6 +540,11 @@ SGLang supports various environment variables that can be u...。
- 代码 diff 细节:
  - `docs_new/src/snippets/autoregressive/minimax-m27-deployment.jsx` modified +41/-3 (44 lines); hunks: -38,6 +38,19 @@ export const MiniMaxM27Deployment = () => {; -115,7 +128,7 @@ export const MiniMaxM27Deployment = () => {
  - `docs_new/src/snippets/autoregressive/minimax-m25-deployment.jsx` modified +16/-0 (16 lines); hunks: -72,7 +72,13 @@ export const MiniMaxM25Deployment = () => {; -102,6 +108,16 @@ export const MiniMaxM25Deployment = () => {
  - `docs_new/docs/references/environment_variables.mdx` modified +5/-0 (5 lines); hunks: -540,6 +540,11 @@ SGLang supports various environment variables that can be u...
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/autoregressive/minimax-m27-deployment.jsx
@@ -38,6 +38,19 @@ export const MiniMaxM27Deployment = () => {
+    precision: {
+      name: 'precision',
+      title: 'Precision',
+      getDynamicItems: (values) => {
+        const hw = values.hardware;
+        const isBlackwell = hw === 'b200' || hw === 'gb300';
diff -- docs_new/src/snippets/autoregressive/minimax-m25-deployment.jsx
@@ -72,7 +72,13 @@ export const MiniMaxM25Deployment = () => {
+    const isBlackwell = hardware === 'b200';
+    const useAllreduceFusion = hardware === 'h200' || hardware === 'b200';
+    if (useAllreduceFusion) {
+      cmd += 'SGLANG_USE_FUSED_PARALLEL_QKNORM=1 \\\n';
+    }
@@ -102,6 +108,16 @@ export const MiniMaxM25Deployment = () => {
diff -- docs_new/docs/references/environment_variables.mdx
@@ -540,6 +540,11 @@ SGLang supports various environment variables that can be used to configure its
```

- 已读文件:
  - docs: `docs_new/src/snippets/autoregressive/minimax-m27-deployment.jsx` modified +41/-3; `docs_new/src/snippets/autoregressive/minimax-m25-deployment.jsx` modified +16/-0; `docs_new/docs/references/environment_variables.mdx` modified +5/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/docs/references/environment_variables.mdx`, `docs_new/src/snippets/autoregressive/minimax-m25-deployment.jsx`, `docs_new/src/snippets/autoregressive/minimax-m27-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #17826 - Support Pipeline and Data Parallelism for MiniMax-M2

- 链接: https://github.com/sgl-project/sglang/pull/17826
- 状态/时间: closed / 2026-06-11
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+167/-70，可读补丁 479 行。

- `python/sglang/srt/models/minimax_m2.py` modified +167/-70 (237 lines); hunks: -16,7 +16,8; -28,7 +29,6; symbols: MiniMaxM2RMSNormTP, __init__, weight_loader, ebias_weight_loader

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -16,7 +16,8 @@
-from typing import Iterable, Optional, Set, Tuple, Union
+from contextlib import nullcontext
+from typing import Iterable, List, Optional, Set, Tuple, Union
@@ -28,7 +29,6 @@
-    get_tensor_model_parallel_rank,
@@ -39,6 +39,11 @@
```

### PR #28060 - docs

- 链接: https://github.com/sgl-project/sglang/pull/28060
- 状态/时间: merged / 2026-06-12
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+967/-2，可读 patch 993 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`；技术摘要: 覆盖「docs」；主要实现面是 `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` added +370/-0 (370 lines); hunks: -0,0 +1,370；`docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` added +93/-0 (93 lines); hunks: -0,0 +1,93；`docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` added +502/-0 (502 lines); hunks: -0,0 +1,502；`docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ metatags:。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` added +370/-0 (370 lines); hunks: -0,0 +1,370
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` added +93/-0 (93 lines); hunks: -0,0 +1,93
  - `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` added +502/-0 (502 lines); hunks: -0,0 +1,502
  - `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ metatags:
  - `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M2.7.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx
@@ -0,0 +1,370 @@
+// MiniMax-M3 cookbook config. Consumed by _deployment.jsx + _playground.jsx;
+// see _deployment.jsx header for the field contract.
+//
+// MXFP8 MoE: validated single-node tp4 on NVIDIA Blackwell — B200 (sm_100),
+// B300 (sm_103), GB300 (sm_103, aarch64 Grace); GB200 (sm_100, aarch64) is
+// inferred-supported (both axes validated above) but not directly benchmarked.
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx
@@ -0,0 +1,93 @@
+// MiniMax-M3 per-cell benchmark numbers, keyed by the same `match` tuple as
+// minimax-m3.jsx cells. See _deployment.jsx for the speed/accuracy schema.
+//
+// SPEED — bench_serving --flush-cache, random isl2048/osl256, max_concurrency 64,
+// CUDA graph on. B200 (tp4, MXFP8, MSA fmha_sm100 path) and H200 (tp8, bf16,
+// built-in Triton sparse) are measured on PR #27944 (run-1; a 3-run mean is
diff -- docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx
@@ -0,0 +1,502 @@
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` added +370/-0; `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` added +93/-0; `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` added +502/-0; `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1; `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M2.7.mdx` modified +0/-1; `docs_new/docs.json` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M2.7.mdx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `docs_new/cookbook/autoregressive/intro.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28062 - docs(minimax-m3): warm-steady-state benchmark numbers

- 链接: https://github.com/sgl-project/sglang/pull/28062
- 状态/时间: merged / 2026-06-12
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+14/-10，可读 patch 56 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(minimax-m3): warm-steady-state benchmark numbers」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`；技术摘要: 覆盖「docs(minimax-m3): warm-steady-state benchmark numbers」；主要实现面是 `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +14/-10 (24 lines); hunks: -3,8 +3,9; -16,8 +17,11。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +14/-10 (24 lines); hunks: -3,8 +3,9; -16,8 +17,11
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx
@@ -3,8 +3,9 @@
-// built-in Triton sparse) are measured on PR #27944 (run-1; a 3-run mean is
-// pending). B300 / GB300 rows are the earlier sglang main (2026-06-11) tp4 MSA
+// built-in Triton sparse) are measured on PR #27944 — warm steady-state from a
+// 3-run sweep (the cold-start first run, ~2x slower, is excluded). B300 / GB300
+// rows are the earlier sglang main (2026-06-11) tp4 MSA
@@ -16,8 +17,11 @@
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +14/-10
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28150 - docs(minimax-m3): add high-concurrency throughput tip for H200 bf16

- 链接: https://github.com/sgl-project/sglang/pull/28150
- 状态/时间: merged / 2026-06-13
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 9 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(minimax-m3): add high-concurrency throughput tip for H200 bf16」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`；技术摘要: 覆盖「docs(minimax-m3): add high-concurrency throughput tip for H200 bf16」；主要实现面是 `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +2/-0 (2 lines); hunks: -152,6 +152,8 @@ The MXFP8 kernels are Blackwell-only, so Hopper (H200) serve...。
- 代码 diff 细节:
  - `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +2/-0 (2 lines); hunks: -152,6 +152,8 @@ The MXFP8 kernels are Blackwell-only, so Hopper (H200) serve...
- 关键代码摘录:

```diff
diff -- docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx
@@ -152,6 +152,8 @@ The MXFP8 kernels are Blackwell-only, so Hopper (H200) serves the full-precision
+**High-concurrency throughput (optional).** On Hopper the sparse prefill runs on the Triton path as a separate eager forward, which briefly stalls the in-flight decode batch under
```

- 已读文件:
  - docs: `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +2/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28207 - docs(minimax-m3): refresh B200 benchmarks (tp8, piecewise) + add GPQA

- 链接: https://github.com/sgl-project/sglang/pull/28207
- 状态/时间: merged / 2026-06-15
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+52/-35，可读 patch 209 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(minimax-m3): refresh B200 benchmarks (tp8, piecewise) + add GPQA」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`；技术摘要: 覆盖「docs(minimax-m3): refresh B200 benchmarks (tp8, piecewise) + add GPQA」；主要实现面是 `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +26/-21 (47 lines); hunks: -2,41 +2,46; -52,7 +57,7 @@ export const benchmarks = [；`docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +16/-6 (22 lines); hunks: -64,11 +64,19 @@ sgl-eval run gsm8k \\; -173,10 +181,12 @@ sgl-eval run gsm8k \\；`docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +10/-8 (18 lines); hunks: -42,7 +42,7 @@ docker pull lmsysorg/sglang:dev-cu13-minimax-m3; -79,26 +79,28 @@ Key characteristics as served by SGLang:。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +26/-21 (47 lines); hunks: -2,41 +2,46; -52,7 +57,7 @@ export const benchmarks = [
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +16/-6 (22 lines); hunks: -64,11 +64,19 @@ sgl-eval run gsm8k \\; -173,10 +181,12 @@ sgl-eval run gsm8k \\
  - `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +10/-8 (18 lines); hunks: -42,7 +42,7 @@ docker pull lmsysorg/sglang:dev-cu13-minimax-m3; -79,26 +79,28 @@ Key characteristics as served by SGLang:
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx
@@ -2,41 +2,46 @@
-// CUDA graph on. B200 (tp4, MXFP8, MSA fmha_sm100 path) and H200 (tp8, bf16,
-// built-in Triton sparse) are measured on PR #27944 — warm steady-state from a
-// 3-run sweep (the cold-start first run, ~2x slower, is excluded). B300 / GB300
-// rows are the earlier sglang main (2026-06-11) tp4 MSA
-// numbers, pending a #27944 re-measure on their own boxes. GB200 is a bare-match
+// CUDA graph on. B200 (tp8, MXFP8, MSA fmha_sm100 path; re-measured 2026-06-15
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx
@@ -64,11 +64,19 @@ sgl-eval run gsm8k \\
+      gpqa_pct:
+`pip install git+https://github.com/sgl-project/sgl-eval
+sgl-eval run gpqa \\
+  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
+  --model {{MODEL_NAME}} \\
+  --temperature 1.0 --top-p 0.95 \\
diff -- docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx
@@ -42,7 +42,7 @@ docker pull lmsysorg/sglang:dev-cu13-minimax-m3
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +26/-21; `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +16/-6; `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +10/-8
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- 链接: https://github.com/sgl-project/sglang/pull/28567
- 状态/时间: merged / 2026-06-18
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 184 个文件，+1865/-1727，可读 patch 8932 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add get_parallel(): a structured accessor for parallel-topology state」；模型线: MiniMax M2/M3 Series；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`；技术摘要: 覆盖「Add get_parallel(): a structured accessor for parallel-topology state」；主要实现面是 `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/apertus.py` modified +686/-687 (1373 lines); hunks: -1,687 +1,686; symbols: ApertusMLP, __init__, forward, ApertusAttention，涉及 `ApertusMLP, __init__, forward`；`python/sglang/srt/models/solar.py` modified +28/-27 (55 lines); hunks: -1,37 +1,14; -54,6 +31,30; symbols: __init__, forward, load_kv_cache_scales，涉及 `__init__, forward, load_kv_cache_scales`；`python/sglang/srt/models/gpt_oss.py` modified +17/-24 (41 lines); hunks: -28,21 +28,13; -76,6 +68,7; symbols: _resolve_moe_input_pad_multiple, __init__，涉及 `_resolve_moe_input_pad_multiple, __init__`；`python/sglang/srt/models/deepseek_v2.py` modified +14/-23 (37 lines); hunks: -47,9 +47,7; -72,12 +70,6; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/apertus.py` modified +686/-687 (1373 lines); hunks: -1,687 +1,686; symbols: ApertusMLP, __init__, forward, ApertusAttention
  - `python/sglang/srt/models/solar.py` modified +28/-27 (55 lines); hunks: -1,37 +1,14; -54,6 +31,30; symbols: __init__, forward, load_kv_cache_scales
  - `python/sglang/srt/models/gpt_oss.py` modified +17/-24 (41 lines); hunks: -28,21 +28,13; -76,6 +68,7; symbols: _resolve_moe_input_pad_multiple, __init__
  - `python/sglang/srt/models/deepseek_v2.py` modified +14/-23 (37 lines); hunks: -47,9 +47,7; -72,12 +70,6; symbols: __init__
  - `python/sglang/srt/layers/communicator.py` modified +13/-19 (32 lines); hunks: -23,8 +23,6; -44,12 +42,7; symbols: apply_aiter_all_reduce_fusion, init_context, should_fuse_mlp_allreduce_with_next_layer, is_same_group_size
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/apertus.py
@@ -1,687 +1,686 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-# Copyright 2025 The SwissAI Initiative
-# Copyright 2023-2024 SGLang Team
-# Licensed under the Apache License, Version 2.0 (the "License");
-# you may not use this file except in compliance with the License.
diff -- python/sglang/srt/models/solar.py
@@ -1,37 +1,14 @@
-# Adapted from
-# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
-# Copyright 2023 The vLLM team.
-# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
-#
-# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
diff -- python/sglang/srt/models/gpt_oss.py
@@ -28,21 +28,13 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/apertus.py` modified +686/-687; `python/sglang/srt/models/solar.py` modified +28/-27; `python/sglang/srt/models/gpt_oss.py` modified +17/-24; `python/sglang/srt/models/deepseek_v2.py` modified +14/-23; `python/sglang/srt/layers/communicator.py` modified +13/-19; `python/sglang/srt/models/qwen3_moe.py` modified +12/-18
- 验证与风险: diff 自带测试面 `python/sglang/test/kits/attention_unittest/attention_methods/dense_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsa_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dual_chunk_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28668 - docs(minimax-m3): add MMMU-Pro accuracy to B200 benchmark card

- 链接: https://github.com/sgl-project/sglang/pull/28668
- 状态/时间: merged / 2026-06-18
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+9/-1，可读 patch 31 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(minimax-m3): add MMMU-Pro accuracy to B200 benchmark card」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`；技术摘要: 覆盖「docs(minimax-m3): add MMMU-Pro accuracy to B200 benchmark card」；主要实现面是 `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +8/-0 (8 lines); hunks: -71,13 +71,21 @@ sgl-eval run gpqa \\；`docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -41,7 +41,7 @@ export const benchmarks = [。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +8/-0 (8 lines); hunks: -71,13 +71,21 @@ sgl-eval run gpqa \\
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -41,7 +41,7 @@ export const benchmarks = [
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx
@@ -71,13 +71,21 @@ sgl-eval run gpqa \\
+      mmmu_pro_pct:
+`pip install git+https://github.com/sgl-project/sgl-eval
+sgl-eval run mmmu_pro \\
+  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
+  --model {{MODEL_NAME}} \\
+  --temperature 1.0 --top-p 0.95 \\
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx
@@ -41,7 +41,7 @@ export const benchmarks = [
-    accuracy: { gpqa_pct: 89.1, gsm8k_pct: 96.5 }, // 2026-06-15, sgl-eval --thinking, recommended sampling (temp 1.0/top_p 0.95), tp8. GSM8K full 1319 = 96.51% (greedy 96.89%). G
+    accuracy: { gpqa_pct: 89.1, gsm8k_pct: 96.5, mmmu_pro_pct: 72.7 }, // 2026-06-15, sgl-eval --thinking, recommended sampling (temp 1.0/top_p 0.95), tp8. GSM8K full 1319 = 96.51
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +8/-0; `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #20489 - fix(dp-attn): fix issues with dp-attention for MiniMax M2 and general…

- 链接: https://github.com/sgl-project/sglang/pull/20489
- 状态/时间: closed / 2026-06-18
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+118/-20，可读补丁 247 行。

- `python/sglang/srt/models/minimax_m2.py` modified +33/-16 (49 lines); hunks: -27,10 +27,14; -244,10 +248,16 @@ def rms_apply_serial(; symbols: rms_apply_serial, MiniMaxM2RMSNormTP, __init__, weight_loader
- `python/sglang/srt/model_executor/model_runner.py` modified +2/-2 (4 lines); hunks: -1976,14 +1976,14 @@ def _dummy_run(self, batch_size: int, run_ctx=None):; symbols: _dummy_run
- `python/sglang/srt/layers/rotary_embedding/base.py` modified +2/-0 (2 lines); hunks: -291,6 +291,8 @@ def forward_cuda(; symbols: forward_cuda
- `PR_DESCRIPTION.md` added +78/-0 (78 lines); hunks: -0,0 +1,78
- `python/sglang/srt/mem_cache/memory_pool.py` modified +3/-2 (5 lines); hunks: -100,9 +100,10 @@ def _set_kv_buffer_impl(; symbols: _set_kv_buffer_impl

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -27,10 +27,14 @@
+    GroupCoordinator,
+    get_attn_tp_group,
+    get_attn_tensor_model_parallel_world_size,
+    get_tp_group,
@@ -244,10 +248,16 @@ def rms_apply_serial(
-    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -1976,14 +1976,14 @@ def _dummy_run(self, batch_size: int, run_ctx=None):
-                    [num_tokens],
+                    [num_tokens] * self.server_args.dp_size,
-                    [num_tokens],
+                    [num_tokens] * self.server_args.dp_size,
diff -- python/sglang/srt/layers/rotary_embedding/base.py
@@ -291,6 +291,8 @@ def forward_cuda(
+            if batch_size == 0:
+                return query, key
```

### PR #20975 - fix(dp-attn): fix issues with dp-attention for MiniMax M2

- 链接: https://github.com/sgl-project/sglang/pull/20975
- 状态/时间: closed / 2026-06-18
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+122/-20，可读补丁 258 行。

- `python/sglang/srt/models/minimax_m2.py` modified +33/-16 (49 lines); hunks: -28,10 +28,14; -247,10 +251,16 @@ def rms_apply_serial(; symbols: rms_apply_serial, MiniMaxM2RMSNormTP, __init__, weight_loader
- `python/sglang/srt/layers/dp_attention.py` modified +4/-0 (4 lines); hunks: -328,6 +328,10 @@ def get_attention_tp_size() -> int:; symbols: get_attention_tp_size, get_attention_tp_world_size, get_attention_cp_group
- `python/sglang/srt/model_executor/model_runner.py` modified +2/-2 (4 lines); hunks: -2121,14 +2121,14 @@ def _dummy_run(self, batch_size: int, run_ctx=None):; symbols: _dummy_run
- `python/sglang/srt/layers/rotary_embedding/base.py` modified +2/-0 (2 lines); hunks: -291,6 +291,8 @@ def forward_cuda(; symbols: forward_cuda
- `PR_DESCRIPTION.md` added +78/-0 (78 lines); hunks: -0,0 +1,78
- `python/sglang/srt/mem_cache/memory_pool.py` modified +3/-2 (5 lines); hunks: -97,9 +97,10 @@ def _set_kv_buffer_impl(; symbols: _set_kv_buffer_impl

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -28,10 +28,14 @@
+    GroupCoordinator,
+    get_attention_tp_group,
+    get_attention_tp_world_size,
+    get_tp_group,
@@ -247,10 +251,16 @@ def rms_apply_serial(
-    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
diff -- python/sglang/srt/layers/dp_attention.py
@@ -328,6 +328,10 @@ def get_attention_tp_size() -> int:
+def get_attention_tp_world_size() -> int:
+    return get_attn_tensor_model_parallel_world_size()
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -2121,14 +2121,14 @@ def _dummy_run(self, batch_size: int, run_ctx=None):
-                    [num_tokens],
+                    [num_tokens] * self.server_args.dp_size,
-                    [num_tokens],
+                    [num_tokens] * self.server_args.dp_size,
```

### PR #20873 - docs: add MiniMax-M2.7 and M2.7-highspeed model support

- 链接: https://github.com/sgl-project/sglang/pull/20873
- 状态/时间: closed / 2026-06-18
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+15/-3，可读补丁 41 行。

- `docs/basic_usage/minimax_m2.md` modified +14/-2 (16 lines); hunks: -1,13 +1,14; -83,3 +84,14 @@ curl http://localhost:8000/v1/chat/completions \
- `docs/supported_models/text_generation/generative_models.md` modified +1/-1 (2 lines); hunks: -37,7 +37,7 @@ in the GitHub search bar.

```diff
diff -- docs/basic_usage/minimax_m2.md
@@ -1,13 +1,14 @@
-# MiniMax M2.5/M2.1/M2 Usage
+# MiniMax M2.7/M2.5/M2.1/M2 Usage
-[MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5), [MiniMax-M2.1](https://huggingface.co/MiniMaxAI/MiniMax-M2.1), and [MiniMax-M2](https://huggingface.co/MiniMaxAI/Min
+[MiniMax-M2.7](https://huggingface.co/MiniMaxAI/MiniMax-M2.7), [MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5), [MiniMax-M2.1](https://huggingface.co/MiniMaxAI/MiniM
+- [MiniMaxAI/MiniMax-M2.7](https://huggingface.co/MiniMaxAI/MiniMax-M2.7)
@@ -83,3 +84,14 @@ curl http://localhost:8000/v1/chat/completions \
diff -- docs/supported_models/text_generation/generative_models.md
@@ -37,7 +37,7 @@ in the GitHub search bar.
-| **MiniMax-M2** (M2, M2.1, M2.5)               | `MiniMaxAI/MiniMax-M2.5`, `MiniMaxAI/MiniMax-M2.1`, `MiniMaxAI/MiniMax-M2` | MiniMax's SOTA LLM for coding & agentic workflows. |
+| **MiniMax-M2** (M2, M2.1, M2.5, M2.7)               | `MiniMaxAI/MiniMax-M2.7`, `MiniMaxAI/MiniMax-M2.5`, `MiniMaxAI/MiniMax-M2.1`, `MiniMaxAI/MiniMax-M2` | MiniMax's SOTA LLM f
```

### PR #28697 - [docs] Add B300 cookbook deployment options

- 链接: https://github.com/sgl-project/sglang/pull/28697
- 状态/时间: merged / 2026-06-19
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 27 个文件，+503/-69，可读 patch 1291 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[docs] Add B300 cookbook deployment options」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`；技术摘要: 覆盖「[docs] Add B300 cookbook deployment options」；主要实现面是 `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167；`docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {；`docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {；`docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {。
- 代码 diff 细节:
  - `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167
  - `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {
  - `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {
  - `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15 (38 lines); hunks: -8,19 +8,19 @@ export const Qwen35Deployment = () => {; -149,7 +149,7 @@ export const Qwen35Deployment = () => {
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx
@@ -0,0 +1,167 @@
+export const InternS1Deployment = () => {
+  const options = {
+    hardware: {
+      name: 'hardware',
+      title: 'Hardware Platform',
+      items: [
diff -- docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx
@@ -9,6 +9,11 @@ const lookupData = {
+      {
+        "id": "b300",
+        "label": "B300",
+        "default": false
+      },
@@ -182,6 +187,66 @@ const lookupData = {
diff -- docs_new/src/snippets/autoregressive/glm-5-deployment.jsx
@@ -4,6 +4,7 @@ export const GLM5Deployment = () => {
```

- 已读文件:
  - docs: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0; `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2; `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16; `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10; `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15; `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx` modified +16/-13
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx`, `docs_new/src/snippets/autoregressive/deepseek-math-v2-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28712 - [minimax-m3] Split 1/4: sparse attention ops + JIT kernels + config foundation

- 链接: https://github.com/sgl-project/sglang/pull/28712
- 状态/时间: merged / 2026-06-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/naive/flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/naive/topk_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py` 等 7 个文件；关联提交 `7c23d2255a1f`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 51 个文件，+11157/-33，可读 patch 11466 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[minimax-m3] Split 1/4: sparse attention ops + JIT kernels + config foundation」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/layers/attention/minimax_sparse_ops/decode/flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/prefill/flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py`；技术摘要: 覆盖「[minimax-m3] Split 1/4: sparse attention ops + JIT kernels + config foundation」；主要实现面是 `python/sglang/srt/layers/attention/minimax_sparse_ops/decode/flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/prefill/flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/minimax_sparse_ops/decode/flash_with_topk_idx.py` added +1065/-0 (1065 lines); hunks: -0,0 +1,1065; symbols: _decode_score_kernel, _decode_score_attn_kernel, _merge_attn_out_kernel, _topk_index_partial_kernel，涉及 `_decode_score_kernel, _decode_score_attn_kernel, _merge_attn_out_kernel`；`python/sglang/srt/layers/attention/minimax_sparse_ops/prefill/flash_with_topk_idx.py` added +563/-0 (563 lines); hunks: -0,0 +1,563; symbols: _flash_attn_fwd_with_block_score_kernel, _topk_index_kernel, flash_prefill_with_topk_index, grid，涉及 `_flash_attn_fwd_with_block_score_kernel, _topk_index_kernel, flash_prefill_with_topk_index`；`python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py` added +480/-0 (480 lines); hunks: -0,0 +1,480; symbols: pytorch_reference, build_inputs, make_seq_lens, _case，涉及 `pytorch_reference, build_inputs, make_seq_lens`；`python/sglang/srt/layers/attention/minimax_sparse_ops/decode/topk_sparse.py` added +419/-0 (419 lines); hunks: -0,0 +1,419; symbols: _gqa_share_sparse_decode_kernel, _merge_topk_attn_out_kernel, flash_decode_with_gqa_share_sparse，涉及 `_gqa_share_sparse_decode_kernel, _merge_topk_attn_out_kernel, flash_decode_with_gqa_share_sparse`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/decode/flash_with_topk_idx.py` added +1065/-0 (1065 lines); hunks: -0,0 +1,1065; symbols: _decode_score_kernel, _decode_score_attn_kernel, _merge_attn_out_kernel, _topk_index_partial_kernel
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/prefill/flash_with_topk_idx.py` added +563/-0 (563 lines); hunks: -0,0 +1,563; symbols: _flash_attn_fwd_with_block_score_kernel, _topk_index_kernel, flash_prefill_with_topk_index, grid
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py` added +480/-0 (480 lines); hunks: -0,0 +1,480; symbols: pytorch_reference, build_inputs, make_seq_lens, _case
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/decode/topk_sparse.py` added +419/-0 (419 lines); hunks: -0,0 +1,419; symbols: _gqa_share_sparse_decode_kernel, _merge_topk_attn_out_kernel, flash_decode_with_gqa_share_sparse
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py` added +362/-0 (362 lines); hunks: -0,0 +1,362; symbols: pytorch_sparse_gqa_reference, build_inputs, _case, make_seq_lens
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/decode/flash_with_topk_idx.py
@@ -0,0 +1,1065 @@
+# Copyright 2025 XunhaoLai. All rights reserved.
+from typing import Optional
+import torch
+import triton
+import triton.language as tl
+from sglang.srt.environ import envs
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/prefill/flash_with_topk_idx.py
@@ -0,0 +1,563 @@
+# Copyright 2025 XunhaoLai. All rights reserved.
+from typing import Optional
+import torch
+import triton
+import triton.language as tl
+from ..common.utils import _bitonic_merge, get_cu_seqblocks, robust_allocator
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py
@@ -0,0 +1,480 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/decode/flash_with_topk_idx.py` added +1065/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/prefill/flash_with_topk_idx.py` added +563/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/decode/topk_sparse.py` added +419/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/prefill/topk_sparse.py` added +356/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` added +353/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` added +234/-0
  - tests: `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py` added +480/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py` added +362/-0
- 验证与风险: diff 自带测试面 `python/sglang/jit_kernel/tests/test_minimax_m3_mxfp8.py`, `python/sglang/jit_kernel/tests/test_minimax_m3_rmsnorm.py`, `python/sglang/jit_kernel/tests/test_moe_topk_sigmoid.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22744 - [NVIDIA] Support TF32 matmul to improve MiniMax gate gemm performance

- 链接: https://github.com/sgl-project/sglang/pull/22744
- 状态/时间: merged / 2026-06-23
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+24/-0，可读 patch 59 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NVIDIA] Support TF32 matmul to improve MiniMax gate gemm performance」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/server_args.py`, `docs_new/docs/advanced_features/server_arguments.mdx`；技术摘要: 覆盖「[NVIDIA] Support TF32 matmul to improve MiniMax gate gemm performance」；主要实现面是 `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/server_args.py`, `docs_new/docs/advanced_features/server_arguments.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/model_executor/model_runner.py` modified +4/-0 (4 lines); hunks: -533,6 +533,10 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/server_args.py` modified +14/-0 (14 lines); hunks: -649,6 +649,10 @@ class ServerArgs:; -4259,6 +4263,10 @@ def _handle_model_specific_adjustments(self):; symbols: ServerArgs, _handle_model_specific_adjustments，涉及 `ServerArgs, _handle_model_specific_adjustments`；`docs_new/docs/advanced_features/server_arguments.mdx` modified +6/-0 (6 lines); hunks: -394,6 +394,12 @@ Please consult the documentation below and [server_args.py]...。
- 代码 diff 细节:
  - `python/sglang/srt/model_executor/model_runner.py` modified +4/-0 (4 lines); hunks: -533,6 +533,10 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/server_args.py` modified +14/-0 (14 lines); hunks: -649,6 +649,10 @@ class ServerArgs:; -4259,6 +4263,10 @@ def _handle_model_specific_adjustments(self):; symbols: ServerArgs, _handle_model_specific_adjustments
  - `docs_new/docs/advanced_features/server_arguments.mdx` modified +6/-0 (6 lines); hunks: -394,6 +394,12 @@ Please consult the documentation below and [server_args.py]...
- 关键代码摘录:

```diff
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -533,6 +533,10 @@ def __init__(
+        # Set float32 matmul precision
+        if server_args.enable_tf32_matmul:
+            torch.set_float32_matmul_precision("high")
diff -- python/sglang/srt/server_args.py
@@ -649,6 +649,10 @@ class ServerArgs:
+    enable_tf32_matmul: A[
+        bool,
+        "Enable float32 matmuls to use TensorFloat32 precision for better performance (via torch.set_float32_matmul_precision). CUDA only.",
+    ] = False
@@ -4259,6 +4263,10 @@ def _handle_model_specific_adjustments(self):
+            self.enable_tf32_matmul = True
diff -- docs_new/docs/advanced_features/server_arguments.mdx
@@ -394,6 +394,12 @@ Please consult the documentation below and [server_args.py](https://github.com/s
+    <tr>
+      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>`--enable-tf32-matmul`</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Enable float32 matmuls to use TensorFloat32 precision for better performance (via torch.set_floa
```

- 已读文件:
  - runtime: `python/sglang/srt/model_executor/model_runner.py` modified +4/-0; `python/sglang/srt/server_args.py` modified +14/-0
  - docs: `docs_new/docs/advanced_features/server_arguments.mdx` modified +6/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/server_args.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28777 - docs(minimax-m3): use published AMD ROCm images

- 链接: https://github.com/sgl-project/sglang/pull/28777
- 状态/时间: merged / 2026-06-23
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+6/-6，可读 patch 26 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(minimax-m3): use published AMD ROCm images」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`；技术摘要: 覆盖「docs(minimax-m3): use published AMD ROCm images」；主要实现面是 `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +5/-5 (10 lines); hunks: -97,11 +97,11 @@ sgl-eval run mmmu_pro \\；`docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +1/-1 (2 lines); hunks: -39,7 +39,7 @@ Then run the **Python** output of the command panel below in t...。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +5/-5 (10 lines); hunks: -97,11 +97,11 @@ sgl-eval run mmmu_pro \\
  - `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +1/-1 (2 lines); hunks: -39,7 +39,7 @@ Then run the **Python** output of the command panel below in t...
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx
@@ -97,11 +97,11 @@ sgl-eval run mmmu_pro \\
-    // AMD ROCm images — pin the exact tag from the validated build (see Configuration Tips).
-    mi300x: "lmsysorg/sglang:<rocm-tag>-rocm700-mi30x",
-    mi325x: "lmsysorg/sglang:<rocm-tag>-rocm700-mi30x",
-    mi350x: "lmsysorg/sglang:<rocm-tag>-rocm720-mi35x",
-    mi355x: "lmsysorg/sglang:<rocm-tag>-rocm720-mi35x",
+    // AMD ROCm images — published M3 builds, by arch (gfx942 -> mi30x, gfx950 -> mi35x).
diff -- docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx
@@ -39,7 +39,7 @@ Then run the **Python** output of the command panel below in that environment. T
-The command panel below fills in the right tag per platform: `dev-cu13-minimax-m3` (CUDA 13 — B300, GB200, GB300), `dev-cu12-minimax-m3` (CUDA 12 — Hopper H200), or `dev-minimax-m
+The command panel below fills in the right tag per platform: `dev-cu13-minimax-m3` (CUDA 13 — B300, GB200, GB300), `dev-cu12-minimax-m3` (CUDA 12 — Hopper H200), or `dev-minimax-m
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +5/-5; `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29250 - Fix MiniMax MSA fallback when fmha plan is unavailable

- 链接: https://github.com/sgl-project/sglang/pull/29250
- 状态/时间: merged / 2026-06-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py`；关联提交 `852467888948`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+115/-46，可读 patch 280 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix MiniMax MSA fallback when fmha plan is unavailable」；模型线: MiniMax M2/M3 Series；类别: 缺陷修复；主要 diff: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py`；技术摘要: 覆盖「Fix MiniMax MSA fallback when fmha plan is unavailable」；主要实现面是 `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +79/-28 (107 lines); hunks: -1,5 +1,6; -11,6 +12,20; symbols: _warn_msa_fallback, minimax_sparse_prefill, minimax_sparse_decode，涉及 `_warn_msa_fallback, minimax_sparse_prefill, minimax_sparse_decode`；`python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` modified +36/-18 (54 lines); hunks: -12,9 +12,34; -24,10 +49,9 @@ def msa_available() -> bool:; symbols: MSAUnavailableError, _load_fmha_sm100, _run_fmha_sm100_plan, msa_available，涉及 `MSAUnavailableError, _load_fmha_sm100, _run_fmha_sm100_plan`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +79/-28 (107 lines); hunks: -1,5 +1,6; -11,6 +12,20; symbols: _warn_msa_fallback, minimax_sparse_prefill, minimax_sparse_decode
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` modified +36/-18 (54 lines); hunks: -12,9 +12,34; -24,10 +49,9 @@ def msa_available() -> bool:; symbols: MSAUnavailableError, _load_fmha_sm100, _run_fmha_sm100_plan, msa_available
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py
@@ -1,5 +1,6 @@
+import logging
@@ -11,6 +12,20 @@
+logger = logging.getLogger(__name__)
+_msa_fallback_warned = False
+def _warn_msa_fallback(err: Exception) -> None:
+    global _msa_fallback_warned
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py
@@ -12,9 +12,34 @@
+class MSAUnavailableError(RuntimeError):
+    """Raised when fmha_sm100 cannot serve the MiniMax MSA path."""
+@functools.lru_cache(maxsize=1)
+def _load_fmha_sm100():
+    try:
+        from fmha_sm100 import fmha_sm100, fmha_sm100_plan
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +79/-28; `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` modified +36/-18
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28713 - [minimax-m3] Split 2/4: mem-cache / HiCache / sparse KV pool

- 链接: https://github.com/sgl-project/sglang/pull/28713
- 状态/时间: merged / 2026-06-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py`, `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py`；关联提交 `592f6c849bf9`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 10 个文件，+1715/-39，可读 patch 1991 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[minimax-m3] Split 2/4: mem-cache / HiCache / sparse KV pool」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py`, `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py`, `python/sglang/srt/model_executor/pool_configurator.py`；技术摘要: 覆盖「[minimax-m3] Split 2/4: mem-cache / HiCache / sparse KV pool」；主要实现面是 `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py`, `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py`, `python/sglang/srt/model_executor/pool_configurator.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py` added +410/-0 (410 lines); hunks: -0,0 +1,410; symbols: _cuda_major, _FakeLayerTransferCounter, __init__, wait_until，涉及 `_cuda_major, _FakeLayerTransferCounter, __init__`；`test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py` added +58/-0 (58 lines); hunks: -0,0 +1,58; symbols: _make_k_only_pool, TestMiniMaxSparsePoolPD, test_contiguous_buf_infos_main_only, test_index_k_state_buf_infos，涉及 `_make_k_only_pool, TestMiniMaxSparsePoolPD, test_contiguous_buf_infos_main_only`；`python/sglang/srt/model_executor/pool_configurator.py` modified +42/-0 (42 lines); hunks: -21,8 +21,12; -200,6 +204,44 @@ def _compute_cell_size(self, mr: ModelRunner, num_layers: i...; symbols: _compute_cell_size，涉及 `_compute_cell_size`；`python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` modified +32/-0 (32 lines); hunks: -8,8 +8,12; -34,6 +38,7; symbols: _init_pools，涉及 `_init_pools`。
- 代码 diff 细节:
  - `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py` added +410/-0 (410 lines); hunks: -0,0 +1,410; symbols: _cuda_major, _FakeLayerTransferCounter, __init__, wait_until
  - `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py` added +58/-0 (58 lines); hunks: -0,0 +1,58; symbols: _make_k_only_pool, TestMiniMaxSparsePoolPD, test_contiguous_buf_infos_main_only, test_index_k_state_buf_infos
  - `python/sglang/srt/model_executor/pool_configurator.py` modified +42/-0 (42 lines); hunks: -21,8 +21,12; -200,6 +204,44 @@ def _compute_cell_size(self, mr: ModelRunner, num_layers: i...; symbols: _compute_cell_size
  - `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` modified +32/-0 (32 lines); hunks: -8,8 +8,12; -34,6 +38,7; symbols: _init_pools
  - `python/sglang/srt/mem_cache/memory_pool.py` modified +516/-35 (551 lines); hunks: -1243,39 +1243,42 @@ def __init__(; -1288,7 +1291,9 @@ def __init__(; symbols: __init__, _create_buffers, get_kv_size_bytes, get_contiguous_buf_infos
- 关键代码摘录:

```diff
diff -- test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py
@@ -0,0 +1,410 @@
+import unittest
+import psutil
+import torch
+from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName
+from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
+from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
diff -- test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py
@@ -0,0 +1,58 @@
+import unittest
+import torch
+from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
+from sglang.test.ci.ci_register import register_cpu_ci
+register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+def _make_k_only_pool(start_layer: int = 0) -> MiniMaxSparseKVPool:
diff -- python/sglang/srt/model_executor/pool_configurator.py
@@ -21,8 +21,12 @@
```

- 已读文件:
  - tests: `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py` added +410/-0; `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py` added +58/-0
  - runtime: `python/sglang/srt/model_executor/pool_configurator.py` modified +42/-0; `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` modified +32/-0; `python/sglang/srt/mem_cache/memory_pool.py` modified +516/-35; `python/sglang/srt/mem_cache/memory_pool_host.py` modified +311/-0; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +261/-1; `python/sglang/srt/mem_cache/hiradix_cache.py` modified +25/-2
- 验证与风险: diff 自带测试面 `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py`, `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py`, `test/registered/unit/mem_cache/test_unified_radix_hicache_dispatch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28714 - [minimax-m3] Split 3/4: disagg K-only index-K transfer

- 链接: https://github.com/sgl-project/sglang/pull/28714
- 状态/时间: merged / 2026-06-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py`；关联提交 `ddc389cf09fc`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+173/-5，可读 patch 263 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[minimax-m3] Split 3/4: disagg K-only index-K transfer」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py`, `python/sglang/srt/disaggregation/mooncake/conn.py`, `python/sglang/srt/disaggregation/nixl/conn.py`；技术摘要: 覆盖「[minimax-m3] Split 3/4: disagg K-only index-K transfer」；主要实现面是 `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py`, `python/sglang/srt/disaggregation/mooncake/conn.py`, `python/sglang/srt/disaggregation/nixl/conn.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py` added +74/-0 (74 lines); hunks: -0,0 +1,74; symbols: _make_k_only_pool, _make_kv_pool, TestMiniMaxSparseDisaggStateKvArgs, test_setup_state_kv_args_single_minimax_component，涉及 `_make_k_only_pool, _make_kv_pool, TestMiniMaxSparseDisaggStateKvArgs`；`python/sglang/srt/disaggregation/mooncake/conn.py` modified +41/-1 (42 lines); hunks: -586,10 +586,15 @@ def _send_kvcache_generic(; -599,7 +604,7 @@ def _send_kvcache_generic(; symbols: _send_kvcache_generic, maybe_send_extra, _send_mamba_state，涉及 `_send_kvcache_generic, maybe_send_extra, _send_mamba_state`；`python/sglang/srt/disaggregation/nixl/conn.py` modified +34/-2 (36 lines); hunks: -1279,10 +1279,14 @@ def _send_kvcache_generic(; -1335,7 +1339,7 @@ def _send_kvcache_generic(; symbols: _send_kvcache_generic, maybe_send_extra，涉及 `_send_kvcache_generic, maybe_send_extra`；`python/sglang/srt/disaggregation/utils.py` modified +15/-2 (17 lines); hunks: -643,15 +643,28 @@ def setup_state_kv_args(; symbols: setup_state_kv_args，涉及 `setup_state_kv_args`。
- 代码 diff 细节:
  - `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py` added +74/-0 (74 lines); hunks: -0,0 +1,74; symbols: _make_k_only_pool, _make_kv_pool, TestMiniMaxSparseDisaggStateKvArgs, test_setup_state_kv_args_single_minimax_component
  - `python/sglang/srt/disaggregation/mooncake/conn.py` modified +41/-1 (42 lines); hunks: -586,10 +586,15 @@ def _send_kvcache_generic(; -599,7 +604,7 @@ def _send_kvcache_generic(; symbols: _send_kvcache_generic, maybe_send_extra, _send_mamba_state
  - `python/sglang/srt/disaggregation/nixl/conn.py` modified +34/-2 (36 lines); hunks: -1279,10 +1279,14 @@ def _send_kvcache_generic(; -1335,7 +1339,7 @@ def _send_kvcache_generic(; symbols: _send_kvcache_generic, maybe_send_extra
  - `python/sglang/srt/disaggregation/utils.py` modified +15/-2 (17 lines); hunks: -643,15 +643,28 @@ def setup_state_kv_args(; symbols: setup_state_kv_args
  - `python/sglang/srt/disaggregation/decode.py` modified +4/-0 (4 lines); hunks: -1058,6 +1058,10 @@ def _swa_ring_payload():; symbols: _swa_ring_payload
- 关键代码摘录:

```diff
diff -- test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py
@@ -0,0 +1,74 @@
+import unittest
+import torch
+from sglang.srt.disaggregation.base.conn import KVArgs, StateType
+from sglang.srt.disaggregation.utils import setup_state_kv_args
+from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
+from sglang.test.ci.ci_register import register_cpu_ci
diff -- python/sglang/srt/disaggregation/mooncake/conn.py
@@ -586,10 +586,15 @@ def _send_kvcache_generic(
+        force_flat: bool = False,
+        ``force_flat`` uses the MLA-style flat (single-buffer-per-layer) layout
+        even on a non-MLA backend, for K-only state buffers (e.g. MiniMax sparse
+        index) whose per-layer list must not be half-split into K/V.
@@ -599,7 +604,7 @@ def _send_kvcache_generic(
-        if self.is_mla_backend:
diff -- python/sglang/srt/disaggregation/nixl/conn.py
@@ -1279,10 +1279,14 @@ def _send_kvcache_generic(
```

- 已读文件:
  - tests: `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py` added +74/-0
  - runtime: `python/sglang/srt/disaggregation/mooncake/conn.py` modified +41/-1; `python/sglang/srt/disaggregation/nixl/conn.py` modified +34/-2; `python/sglang/srt/disaggregation/utils.py` modified +15/-2; `python/sglang/srt/disaggregation/decode.py` modified +4/-0; `python/sglang/srt/disaggregation/prefill.py` modified +4/-0; `python/sglang/srt/disaggregation/base/conn.py` modified +1/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28715 - [minimax-m3] Split 4/4: model + VL + glue + function-call + fp8 quant + generic infra

- 链接: https://github.com/sgl-project/sglang/pull/28715
- 状态/时间: merged / 2026-07-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/minimax_vl.py`, `python/sglang/srt/function_call/minimax_m3.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py` 等 8 个文件；关联提交 `0663ebc783e6`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 46 个文件，+7486/-483，可读 patch 9190 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[minimax-m3] Split 4/4: model + VL + glue + function-call + fp8 quant + generic infra」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_vl_common.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`；技术摘要: 覆盖「[minimax-m3] Split 4/4: model + VL + glue + function-call + fp8 quant + generic infra」；主要实现面是 `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_vl_common.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m3.py` added +1690/-0 (1690 lines); hunks: -0,0 +1,1690; symbols: MultiHeadRMSNorm, __init__, weight_loader, forward，涉及 `MultiHeadRMSNorm, __init__, weight_loader`；`python/sglang/srt/models/minimax_vl_common.py` added +882/-0 (882 lines); hunks: -0,0 +1,882; symbols: CLIPVisionConfig, from_dict, MiniMaxVLMultiModalProjector, __init__，涉及 `CLIPVisionConfig, from_dict, MiniMaxVLMultiModalProjector`；`python/sglang/srt/layers/attention/minimax_sparse_backend.py` added +602/-0 (602 lines); hunks: -0,0 +1,602; symbols: MiniMaxSparseAttnBackend, __init__, init_forward_metadata_out_graph, _prepare_msa_decode_meta，涉及 `MiniMaxSparseAttnBackend, __init__, init_forward_metadata_out_graph`；`python/sglang/srt/function_call/minimax_m3.py` added +542/-0 (542 lines); hunks: -0,0 +1,542; symbols: MinimaxM3Detector, __init__, _normalize_tag_spacing, _flushable_prefix_length，涉及 `MinimaxM3Detector, __init__, _normalize_tag_spacing`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` added +1690/-0 (1690 lines); hunks: -0,0 +1,1690; symbols: MultiHeadRMSNorm, __init__, weight_loader, forward
  - `python/sglang/srt/models/minimax_vl_common.py` added +882/-0 (882 lines); hunks: -0,0 +1,882; symbols: CLIPVisionConfig, from_dict, MiniMaxVLMultiModalProjector, __init__
  - `python/sglang/srt/layers/attention/minimax_sparse_backend.py` added +602/-0 (602 lines); hunks: -0,0 +1,602; symbols: MiniMaxSparseAttnBackend, __init__, init_forward_metadata_out_graph, _prepare_msa_decode_meta
  - `python/sglang/srt/function_call/minimax_m3.py` added +542/-0 (542 lines); hunks: -0,0 +1,542; symbols: MinimaxM3Detector, __init__, _normalize_tag_spacing, _flushable_prefix_length
  - `test/registered/unit/function_call/test_minimax_m3_detector.py` added +539/-0 (539 lines); hunks: -0,0 +1,539; symbols: _make_tools, _wire, _segments, _collect_streamed_tool_calls
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -0,0 +1,1690 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/models/minimax_vl_common.py
@@ -0,0 +1,882 @@
+# SPDX-License-Identifier: Apache-2.0
+import logging
+from dataclasses import dataclass, fields
+from typing import List, Optional, Tuple
+import numpy as np
+import torch
diff -- python/sglang/srt/layers/attention/minimax_sparse_backend.py
@@ -0,0 +1,602 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m3.py` added +1690/-0; `python/sglang/srt/models/minimax_vl_common.py` added +882/-0; `python/sglang/srt/layers/attention/minimax_sparse_backend.py` added +602/-0; `python/sglang/srt/function_call/minimax_m3.py` added +542/-0; `python/sglang/srt/models/minimax_m3_vl.py` added +372/-0; `python/sglang/srt/multimodal/processors/minimax_m3_vl.py` added +283/-0
  - tests: `test/registered/unit/function_call/test_minimax_m3_detector.py` added +539/-0
- 验证与风险: diff 自带测试面 `test/registered/attention/test_trtllm_mha_graph_metadata.py`, `test/registered/jit/benchmark/bench_per_token_group_quant_8bit.py`, `test/registered/jit/benchmark/bench_post_reorder_deepgemm.py`, `test/registered/jit/minimax/test_minimax_fused_qkv_index_gemm.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #30793 - [Kernel] Migrate linear-attention, MiniMax-sparse and diffusion kernels to sglang.kernels (RFC #29630, Phase 2.5, 6/7)

- 链接: https://github.com/sgl-project/sglang/pull/30793
- 状态/时间: merged / 2026-07-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/__init__.py`, `python/sglang/kernels/ops/attention/minimax_sparse/common/index.py`, `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` 等 10 个文件；关联提交 `c00131ebaaeb`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 44 个文件，+238/-168，可读 patch 621 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Kernel] Migrate linear-attention, MiniMax-sparse and diffusion kernels to sglang.kernels (RFC #29630, Phase 2.5, 6/7)」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py`；技术摘要: 覆盖「[Kernel] Migrate linear-attention, MiniMax-sparse and diffusion kernels to sglang.kernels (RFC #29630, Phase 2.5, 6/7)」；主要实现面是 `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +14/-6 (20 lines); hunks: -5,12 +5,20；`python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py` modified +2/-2 (4 lines); hunks: -3,10 +3,10；`python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7；`python/sglang/kernels/ops/attention/__init__.py` modified +26/-0 (26 lines); hunks: -43,6 +43,32。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +14/-6 (20 lines); hunks: -5,12 +5,20
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py` modified +2/-2 (4 lines); hunks: -3,10 +3,10
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7
  - `python/sglang/kernels/ops/attention/__init__.py` modified +26/-0 (26 lines); hunks: -43,6 +43,32
  - `python/sglang/kernels/ops/attention/linear/__init__.py` added +1/-0 (1 lines); hunks: -0,0 +1
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py
@@ -5,12 +5,20 @@
-from .common.index import topk_index_reduce
-from .common.utils import get_cu_seqblocks
-from .decode.flash_with_topk_idx import flash_decode_with_topk_idx
-from .decode.topk_sparse import flash_decode_with_gqa_share_sparse
-from .prefill.flash_with_topk_idx import flash_prefill_with_topk_index
-from .prefill.topk_sparse import flash_prefill_with_gqa_share_sparse
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py
@@ -3,10 +3,10 @@
-from sglang.srt.environ import envs
-from sglang.srt.layers.attention.minimax_sparse_ops.decode.flash_with_topk_idx import (
+from sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx import (
+from sglang.srt.environ import envs
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py
@@ -10,7 +10,7 @@
-from sglang.srt.layers.attention.minimax_sparse_ops.decode.topk_sparse import (
+from sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse import (
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +14/-6; `python/sglang/kernels/ops/attention/__init__.py` modified +26/-0; `python/sglang/kernels/ops/attention/linear/__init__.py` added +1/-0; `python/sglang/kernels/ops/attention/minimax_sparse/__init__.py` added +1/-0; `python/sglang/kernels/ops/attention/linear/gdn_blackwell/__init__.py` renamed +0/-0; `python/sglang/kernels/ops/attention/linear/kda_blackwell/__init__.py` renamed +0/-0
  - tests: `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py` modified +2/-2; `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py` modified +1/-1
- 验证与风险: diff 自带测试面 `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_sparse_gqa.py`, `test/registered/attention/test_gdn_prefill_cutedsl.py`, `test/registered/attention/test_kda_prefill_cutedsl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #31819 - docs(cookbook): revert MiniMax-M3 to dev image (model not yet in a release)

- 链接: https://github.com/sgl-project/sglang/pull/31819
- 状态/时间: merged / 2026-07-20
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+14/-11，可读 patch 55 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): revert MiniMax-M3 to dev image (model not yet in a release)」；模型线: MiniMax M2/M3 Series；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`；技术摘要: 覆盖「docs(cookbook): revert MiniMax-M3 to dev image (model not yet in a release)」；主要实现面是 `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +10/-8 (18 lines); hunks: -92,13 +92,15 @@ sgl-eval run mmmu_pro \\; -198,7 +200,7 @@ sgl-eval run mmmu_pro \\；`docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +4/-3 (7 lines); hunks: -35,10 +35,11 @@ Then run the **Python** output of the command panel below in...; -86,7 +87,7 @@ Key characteristics as served by SGLang:。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +10/-8 (18 lines); hunks: -92,13 +92,15 @@ sgl-eval run mmmu_pro \\; -198,7 +200,7 @@ sgl-eval run mmmu_pro \\
  - `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +4/-3 (7 lines); hunks: -35,10 +35,11 @@ Then run the **Python** output of the command panel below in...; -86,7 +87,7 @@ Key characteristics as served by SGLang:
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx
@@ -92,13 +92,15 @@ sgl-eval run mmmu_pro \\
-    // lmsysorg/sglang:latest (cu13, multi-arch amd64+arm64) covers H200 + all
-    // Blackwell (incl. sm_103 B300/GB300 and Grace arm64).
-    b200: "lmsysorg/sglang:latest",
-    b300: "lmsysorg/sglang:latest",
-    gb200: "lmsysorg/sglang:latest",
-    gb300: "lmsysorg/sglang:latest",
diff -- docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx
@@ -35,10 +35,11 @@ Then run the **Python** output of the command panel below in that environment. T
-docker pull lmsysorg/sglang:latest
+# Pull the M3 image the command panel selects for your platform, e.g.:
+docker pull lmsysorg/sglang:dev-cu13-minimax-m3
-On NVIDIA the command panel below uses `lmsysorg/sglang:latest` (CUDA 13, multi-arch — H200 + all Blackwell). On AMD Instinct it uses the matching ROCm image (MI300X/MI325X → `aig
+The command panel below fills in the right tag per platform: `dev-cu13-minimax-m3` (CUDA 13 — B300, GB200, GB300), `dev-cu12-minimax-m3` (CUDA 12 — Hopper H200), or `dev-minimax-m
@@ -86,7 +87,7 @@ Key characteristics as served by SGLang:
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +10/-8; `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +4/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #30613 - [AMD] Nightly Test Coverage - Minimax-M3-MXFP8 Accuracy Test

- 链接: https://github.com/sgl-project/sglang/pull/30613
- 状态/时间: merged / 2026-07-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py`；关联提交 `1d0cd2e473e4`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+351/-0，可读 patch 394 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Nightly Test Coverage - Minimax-M3-MXFP8 Accuracy Test」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py`；技术摘要: 覆盖「[AMD] Nightly Test Coverage - Minimax-M3-MXFP8 Accuracy Test」；主要实现面是 `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py` added +267/-0 (267 lines); hunks: -0,0 +1,267; symbols: ModelConfig, __post_init__, get_display_name, get_answer_value，涉及 `ModelConfig, __post_init__, get_display_name`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py` added +267/-0 (267 lines); hunks: -0,0 +1,267; symbols: ModelConfig, __post_init__, get_display_name, get_answer_value
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py
@@ -0,0 +1,267 @@
+"""MI35x MiniMax-M3 MXFP8 GSM8K Chat+Thinking Evaluation Test (4-GPU, TP=4)
+Tests MiniMax-M3 (MXFP8 checkpoint) with TP=4 on MI35x. MI35x (gfx950 / CDNA4)
+has hardware MX-scaled matmul, so the MXFP8 MoE weights are served natively;
+you still pass `--quantization mxfp8`. Serves with the aiter attention backend,
+fp8 (e4m3) KV cache, and radix cache disabled — validated accuracy-neutral vs
+the bf16-KV / triton-attn baseline (0.972 vs 0.970 on GSM8K chat+thinking).
```

- 已读文件:
  - tests: `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py` added +267/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #31989 - feat: Support nvidia/MiniMax-M3-NVFP4

- 链接: https://github.com/sgl-project/sglang/pull/31989
- 状态/时间: merged / 2026-07-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py`；关联提交 `a6221d776fe1`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+156/-16，可读 patch 340 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「feat: Support nvidia/MiniMax-M3-NVFP4」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py`；技术摘要: 覆盖「feat: Support nvidia/MiniMax-M3-NVFP4」；主要实现面是 `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m3.py` modified +18/-0 (18 lines); hunks: -79,6 +79,7; -1418,6 +1419,15 @@ def forward(; symbols: forward, MiniMaxM3SparseForCausalLM, __init__, determine_num_fused_shared_experts，涉及 `forward, MiniMaxM3SparseForCausalLM, __init__`；`python/sglang/srt/models/minimax_m3_vl.py` modified +18/-0 (18 lines); hunks: -42,6 +42,7; -54,6 +55,15; symbols: MiniMaxM3SparseForConditionalGeneration, __init__, _determine_num_fused_shared_experts，涉及 `MiniMaxM3SparseForConditionalGeneration, __init__, _determine_num_fused_shared_experts`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +18/-0 (18 lines); hunks: -79,6 +79,7; -1418,6 +1419,15 @@ def forward(; symbols: forward, MiniMaxM3SparseForCausalLM, __init__, determine_num_fused_shared_experts
  - `python/sglang/srt/models/minimax_m3_vl.py` modified +18/-0 (18 lines); hunks: -42,6 +42,7; -54,6 +55,15; symbols: MiniMaxM3SparseForConditionalGeneration, __init__, _determine_num_fused_shared_experts
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -79,6 +79,7 @@
+from sglang.srt.models.utils import WeightsMapper
@@ -1418,6 +1419,15 @@ def forward(
+    hf_to_sglang_mapper = WeightsMapper(
+        orig_to_new_substr={".block_sparse_moe.": ".mlp."}
+    )
+    packed_modules_mapping = {
diff -- python/sglang/srt/models/minimax_m3_vl.py
@@ -42,6 +42,7 @@
+from sglang.srt.models.utils import WeightsMapper
@@ -54,6 +55,15 @@
+    hf_to_sglang_mapper = WeightsMapper(
+        orig_to_new_substr={".block_sparse_moe.": ".mlp."}
+    )
+    packed_modules_mapping = {
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +18/-0; `python/sglang/srt/models/minimax_m3_vl.py` modified +18/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/model_loader/test_modelopt_loader.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #30971 - [minimax-m3] fp8 attention GEMMs on SM100 (fp8_e4m3 KV + trtllm_mha)

- 链接: https://github.com/sgl-project/sglang/pull/30971
- 状态/时间: merged / 2026-08-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh`, `python/sglang/kernels/ops/attention/minimax_decode_topk.py`, `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` 等 12 个文件；关联提交 `bae8eb8d6caa`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 23 个文件，+1768/-147，可读 patch 2889 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[minimax-m3] fp8 attention GEMMs on SM100 (fp8_e4m3 KV + trtllm_mha)」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_fp8_attn_gemm.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_msa_fp8_parity.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py`；技术摘要: 覆盖「[minimax-m3] fp8 attention GEMMs on SM100 (fp8_e4m3 KV + trtllm_mha)」；主要实现面是 `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_fp8_attn_gemm.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_msa_fp8_parity.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_fp8_attn_gemm.py` added +455/-0 (455 lines); hunks: -0,0 +1,455; symbols: qdq, build_decode_inputs, build_prefill_inputs, run_step3_decode，涉及 `qdq, build_decode_inputs, build_prefill_inputs`；`python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_msa_fp8_parity.py` added +286/-0 (286 lines); hunks: -0,0 +1,286; symbols: qdq, build_paged_inputs, make_topk_idx, _decode_setup，涉及 `qdq, build_paged_inputs, make_topk_idx`；`python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` modified +129/-42 (171 lines); hunks: -3,6 +3,14; -11,11 +19,32; symbols: MSAUnavailableError, _check_msa_dtypes, _load_fmha_sm100, msa_sparse_prefill_main，涉及 `MSAUnavailableError, _check_msa_dtypes, _load_fmha_sm100`；`python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +73/-9 (82 lines); hunks: -18,19 +18,34; -72,19 +87,26 @@ def __init__(self, runner: ModelRunner):; symbols: _quant_q_fp8, MiniMaxSparseAttnBackend, __init__，涉及 `_quant_q_fp8, MiniMaxSparseAttnBackend, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_fp8_attn_gemm.py` added +455/-0 (455 lines); hunks: -0,0 +1,455; symbols: qdq, build_decode_inputs, build_prefill_inputs, run_step3_decode
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_msa_fp8_parity.py` added +286/-0 (286 lines); hunks: -0,0 +1,286; symbols: qdq, build_paged_inputs, make_topk_idx, _decode_setup
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` modified +129/-42 (171 lines); hunks: -3,6 +3,14; -11,11 +19,32; symbols: MSAUnavailableError, _check_msa_dtypes, _load_fmha_sm100, msa_sparse_prefill_main
  - `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +73/-9 (82 lines); hunks: -18,19 +18,34; -72,19 +87,26 @@ def __init__(self, runner: ModelRunner):; symbols: _quant_q_fp8, MiniMaxSparseAttnBackend, __init__
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +36/-0 (36 lines); hunks: -67,6 +67,12 @@ def minimax_sparse_prefill(; -106,6 +112,9 @@ def minimax_sparse_prefill(; symbols: minimax_sparse_prefill
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_fp8_attn_gemm.py
@@ -0,0 +1,455 @@
+"""Unit tests for fp8 (fp8 attn-GEMM mode) support in the M3 sparse Triton kernels.
+Strategy: quantize random bf16 tensors to fp8_e4m3fn, then compare the fp8
+kernel run against the SAME kernel run in bf16 on the *dequantized* tensors.
+Both runs see numerically identical Q/K values, so the QK GEMMs match closely
+and top-k selection is stable; the only intended divergence is the fp8 PV MMA
+(P quantized to e4m3), which the tolerances cover. This isolates kernel
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_msa_fp8_parity.py
@@ -0,0 +1,286 @@
+"""Parity tests for MSA (fmha_sm100) all-fp8 sparse attention (fp8 attn-GEMM mode).
+No upstream fp8 test exists for fmha_sm100's cutlass sparse-decode path, so
+this is the reference check: MSA fp8 vs the Triton fp8 sparse kernels on the
+same quantized tensors, plus fp8-vs-bf16 error bounds and CUDA-graph
+capture/replay bit-exactness of the fp8 decode.
+Both fp8 paths quantize the unnormalized softmax P to e4m3 before the PV MMA,
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py
@@ -3,6 +3,14 @@
```

- 已读文件:
  - tests: `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_fp8_attn_gemm.py` added +455/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_msa_fp8_parity.py` added +286/-0
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/msa.py` modified +129/-42; `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +73/-9; `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +36/-0; `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py` modified +73/-17; `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +56/-12; `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +54/-7
- 验证与风险: diff 自带测试面 `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_fp8_attn_gemm.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/tests/test_msa_fp8_parity.py`, `test/registered/attention/unittests/dense/test_trtllm_mha.py`, `test/registered/unit/test_model_overrides.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #33402 - [AMD] Enable block-fp8 + quick INT4 all-reduce in MiniMax-M3 MI35x nightly Test

- 链接: https://github.com/sgl-project/sglang/pull/33402
- 状态/时间: merged / 2026-08-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py`；关联提交 `eaf5c29cc5a1`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+15/-1，可读 patch 35 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Enable block-fp8 + quick INT4 all-reduce in MiniMax-M3 MI35x nightly Test」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py`；技术摘要: 覆盖「[AMD] Enable block-fp8 + quick INT4 all-reduce in MiniMax-M3 MI35x nightly Test」；主要实现面是 `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py` modified +15/-1 (16 lines); hunks: -72,12 +72,17 @@ def get_display_name(self) -> str:; -102,6 +107,15 @@ def get_display_name(self) -> str:; symbols: get_display_name，涉及 `get_display_name`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py` modified +15/-1 (16 lines); hunks: -72,12 +72,17 @@ def get_display_name(self) -> str:; -102,6 +107,15 @@ def get_display_name(self) -> str:; symbols: get_display_name
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py
@@ -72,12 +72,17 @@ def get_display_name(self) -> str:
+    # MXFP8 + aiter attn + fp8 KV, with the block-fp8 linear path (PR #32036)
+    # and custom/quick INT4 all-reduce (PR #32230) opted in. Both are opt-in
+    # via env: on gfx950 block convert is not automatic
+    # (mxfp8_block_convert_required() is False), and the M3 overrides otherwise
+    # force --disable-custom-all-reduce.
-        variant="TP4+MXFP8+aiterAttn+fp8KV",
```

- 已读文件:
  - tests: `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py` modified +15/-1
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_minimax_m3_tp4_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #33962 - enable TRT-LLM for MiniMax M3 by preserving SwiGLU params

- 链接: https://github.com/sgl-project/sglang/pull/33962
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`；关联提交 `e226bb711c25`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+68/-2，可读 patch 195 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「enable TRT-LLM for MiniMax M3 by preserving SwiGLU params」；模型线: MiniMax M2/M3 Series；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/minimax_m3.py`；技术摘要: 覆盖「enable TRT-LLM for MiniMax M3 by preserving SwiGLU params」；主要实现面是 `python/sglang/srt/models/minimax_m3.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m3.py` modified +1/-0 (1 lines); hunks: -323,6 +323,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +1/-0 (1 lines); hunks: -323,6 +323,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -323,6 +323,7 @@ def __init__(
+            gemm1_beta=1.0,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/moe/flashinfer_trtllm_moe.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py`, `python/sglang/srt/layers/moe/moe_runner/base.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31956 - Optimize MiniMax-M2.7 on CPU

- 链接: https://github.com/sgl-project/sglang/pull/31956
- 状态/时间: merged / 2026-08-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `3f6ef01322ca`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+687/-72，可读 patch 979 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Optimize MiniMax-M2.7 on CPU」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/minimax_m2.py`；技术摘要: 覆盖「Optimize MiniMax-M2.7 on CPU」；主要实现面是 `python/sglang/srt/models/minimax_m2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m2.py` modified +20/-4 (24 lines); hunks: -482,10 +482,26 @@ def _forward_fused(self, q: torch.Tensor, k: torch.Tensor):; symbols: _forward_fused, _forward_cpu, MiniMaxM2MoE，涉及 `_forward_fused, _forward_cpu, MiniMaxM2MoE`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +20/-4 (24 lines); hunks: -482,10 +482,26 @@ def _forward_fused(self, q: torch.Tensor, k: torch.Tensor):; symbols: _forward_fused, _forward_cpu, MiniMaxM2MoE
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -482,10 +482,26 @@ def _forward_fused(self, q: torch.Tensor, k: torch.Tensor):
-        # TODO: add c++ kernel for cpu
-        q = self._q_norm(q.contiguous())
-        k = self._k_norm(k.contiguous())
-        return q, k
+        if self._world_size > 1:
+            sum_sq = torch.ops.sgl_kernel.fused_qk_rmsnorm_sumsq_cpu(q, k)
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +20/-4
- 验证与风险: diff 自带测试面 `test/registered/cpu/test_norm.py`, `test/registered/cpu/test_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #32941 - [minimax m3][npu]Adaptation of Minimax M3(w8a8) for NPU platforms [1/2]

- 链接: https://github.com/sgl-project/sglang/pull/32941
- 状态/时间: merged / 2026-08-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/hardware_backend/npu/modules/minimax_m3_processor.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py`, `test/manual/minimax_m3/test_npu_memory_pool.py` 等 6 个文件；关联提交 `bca8ed4afc03`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 18 个文件，+2316/-177，可读 patch 2962 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[minimax m3][npu]Adaptation of Minimax M3(w8a8) for NPU platforms [1/2]」；模型线: MiniMax M2/M3 Series；类别: 模型实现调整；主要 diff: `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py`；技术摘要: 覆盖「[minimax m3][npu]Adaptation of Minimax M3(w8a8) for NPU platforms [1/2]」；主要实现面是 `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +1201/-141 (1342 lines); hunks: -1,7 +1,9; -11,21 +13,87; symbols: _native_indexer_enabled, _native_attn_enabled, _kv_cache_to_bnsd, _idx_cache_to_bnsd，涉及 `_native_indexer_enabled, _native_attn_enabled, _kv_cache_to_bnsd`；`python/sglang/srt/models/minimax_m3.py` modified +115/-17 (132 lines); hunks: -42,7 +42,9; -89,13 +91,15; symbols: build_minimax_fused_qkv_index, MiniMaxM3MLP, _swigluoai_fused, __init__，涉及 `build_minimax_fused_qkv_index, MiniMaxM3MLP, _swigluoai_fused`；`python/sglang/srt/models/minimax_m3_vl.py` modified +41/-0 (41 lines); hunks: -135,6 +135,9 @@ def __init__(; -197,6 +200,36 @@ def get_video_feature(self, items: List[MultimodalDataItem]...; symbols: __init__, shared_experts_fusion_disable_reason, get_video_feature, get_input_embeddings，涉及 `__init__, shared_experts_fusion_disable_reason, get_video_feature`；`python/sglang/srt/hardware_backend/npu/modules/minimax_m3_processor.py` added +301/-0 (301 lines); hunks: -0,0 +1,301; symbols: _round_by_factor, _ceil_by_factor, _floor_by_factor, _smart_resize，涉及 `_round_by_factor, _ceil_by_factor, _floor_by_factor`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +1201/-141 (1342 lines); hunks: -1,7 +1,9; -11,21 +13,87; symbols: _native_indexer_enabled, _native_attn_enabled, _kv_cache_to_bnsd, _idx_cache_to_bnsd
  - `python/sglang/srt/models/minimax_m3.py` modified +115/-17 (132 lines); hunks: -42,7 +42,9; -89,13 +91,15; symbols: build_minimax_fused_qkv_index, MiniMaxM3MLP, _swigluoai_fused, __init__
  - `python/sglang/srt/models/minimax_m3_vl.py` modified +41/-0 (41 lines); hunks: -135,6 +135,9 @@ def __init__(; -197,6 +200,36 @@ def get_video_feature(self, items: List[MultimodalDataItem]...; symbols: __init__, shared_experts_fusion_disable_reason, get_video_feature, get_input_embeddings
  - `python/sglang/srt/hardware_backend/npu/modules/minimax_m3_processor.py` added +301/-0 (301 lines); hunks: -0,0 +1,301; symbols: _round_by_factor, _ceil_by_factor, _floor_by_factor, _smart_resize
  - `test/manual/minimax_m3/test_npu_topk.py` added +193/-0 (193 lines); hunks: -0,0 +1,193; symbols: _install_fake_modules, l1_norm, Recorder, on_select_experts
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_backend.py
@@ -1,7 +1,9 @@
-from typing import TYPE_CHECKING, Optional
+import os
+from types import SimpleNamespace
+from typing import TYPE_CHECKING, Optional, Tuple
@@ -11,21 +13,87 @@
+from sglang.srt.environ import envs
diff -- python/sglang/srt/models/minimax_m3.py
@@ -42,7 +42,9 @@
-from sglang.srt.layers.dp_attention import is_dp_attention_enabled
+from sglang.srt.layers.dp_attention import (
+    is_dp_attention_enabled,
+)
@@ -89,13 +91,15 @@
+    is_npu,
diff -- python/sglang/srt/models/minimax_m3_vl.py
@@ -135,6 +135,9 @@ def __init__(
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +1201/-141; `python/sglang/srt/models/minimax_m3.py` modified +115/-17; `python/sglang/srt/models/minimax_m3_vl.py` modified +41/-0; `python/sglang/srt/hardware_backend/npu/modules/minimax_m3_processor.py` added +301/-0
  - tests: `test/manual/minimax_m3/test_npu_topk.py` added +193/-0; `test/manual/minimax_m3/test_npu_memory_pool.py` added +176/-0
- 验证与风险: diff 自带测试面 `test/manual/minimax_m3/test_npu_memory_pool.py`, `test/manual/minimax_m3/test_npu_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #34542 - [MiniMax-M3] Overlap shared and routed experts

- 链接: https://github.com/sgl-project/sglang/pull/34542
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`；关联提交 `c939307e8aaa`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+29/-6，可读 patch 102 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[MiniMax-M3] Overlap shared and routed experts」；模型线: MiniMax M2/M3 Series；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/minimax_m3.py`；技术摘要: 覆盖「[MiniMax-M3] Overlap shared and routed experts」；主要实现面是 `python/sglang/srt/models/minimax_m3.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m3.py` modified +29/-6 (35 lines); hunks: -79,13 +79,14; -312,10 +313,12 @@ def __init__(; symbols: __init__, forward_normal, _forward_router_experts, forward_deepep，涉及 `__init__, forward_normal, _forward_router_experts`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +29/-6 (35 lines); hunks: -79,13 +79,14; -312,10 +313,12 @@ def __init__(; symbols: __init__, forward_normal, _forward_router_experts, forward_deepep
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -79,13 +79,14 @@
+from sglang.srt.model_executor.runner import get_is_capture_mode
-from sglang.srt.runtime_context import get_exec, get_parallel
+from sglang.srt.runtime_context import get_exec, get_parallel, get_stream
@@ -312,10 +313,12 @@ def __init__(
+        alt_stream: Optional[torch.cuda.Stream] = None,
+        self.alt_stream = alt_stream
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +29/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32099 - [AMD] MiniMax-M3 : Fuse QKV+index proj for block-fp8

- 链接: https://github.com/sgl-project/sglang/pull/32099
- 状态/时间: merged / 2026-08-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`；关联提交 `f7101b0ae626`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+12/-8，可读 patch 34 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] MiniMax-M3 : Fuse QKV+index proj for block-fp8」；模型线: MiniMax M2/M3 Series；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/minimax_m3.py`；技术摘要: 覆盖「[AMD] MiniMax-M3 : Fuse QKV+index proj for block-fp8」；主要实现面是 `python/sglang/srt/models/minimax_m3.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/minimax_m3.py` modified +12/-8 (20 lines); hunks: -194,9 +194,18 @@ def __init__(; -819,11 +828,6 @@ def maybe_build_fused_qkv_index(self) -> None:; symbols: __init__, forward, maybe_build_fused_qkv_index，涉及 `__init__, forward, maybe_build_fused_qkv_index`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +12/-8 (20 lines); hunks: -194,9 +194,18 @@ def __init__(; -819,11 +828,6 @@ def maybe_build_fused_qkv_index(self) -> None:; symbols: __init__, forward, maybe_build_fused_qkv_index
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -194,9 +194,18 @@ def __init__(
-            # Must derive the backend scale layout here: the loader skips this
-            # module (see ``_qm``), so it won't run process_weights_after_loading.
-            quant_method._process_mxfp8_linear_weight_scale(self)
+            # The loader skips this module (see ``_qm``), so run the weight
+            # post-process here instead of process_weights_after_loading.
+            if getattr(quant_method, "convert_mxfp8_to_block", False):
```

- 已读文件:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +12/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18310 - [Fix] MiniMax-M2.1 CUDA Graph + torch.compile crashes due to outplace_all_reduce being traced by Dynamo

- 链接: https://github.com/sgl-project/sglang/pull/18310
- 状态/时间: closed / 2026-08-20
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+8/-0，可读补丁 15 行。

- `python/sglang/srt/distributed/parallel_state.py` modified +8/-0 (8 lines); hunks: -586,6 +586,14 @@ def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:; symbols: all_reduce

```diff
diff -- python/sglang/srt/distributed/parallel_state.py
@@ -586,6 +586,14 @@ def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
+        # IMPORTANT:
+        # Never allow Dynamo/Inductor to trace the out-of-place all-reduce path.
+        # If it gets traced, it will appear in compiled code and break CUDA graph replay.
+        # Reference: https://github.com/sgl-project/sglang/issues/16102
+        if hasattr(torch, "_dynamo") and torch._dynamo.is_compiling():
+            torch.ops.sglang.inplace_all_reduce(input_, group_name=self.unique_name)
```

### PR #36142 - [AMD][CI] Add MiniMax-M3-MXFP8 MI35x nightly perf benchmark

- 链接: https://github.com/sgl-project/sglang/pull/36142
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/perf/mi35x/test_minimax_m3_perf_mi35x.py`；关联提交 `6569125e3ad9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+164/-47，可读 patch 261 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/perf/mi35x/test_minimax_m3_perf_mi35x.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: TestNightlyMiniMaxM3PerformanceMI35x, setUpClass, test_bench_minimax_m3，涉及 `TestNightlyMiniMaxM3PerformanceMI35x, setUpClass, test_bench_minimax_m3`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_minimax_m3_perf_mi35x.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: TestNightlyMiniMaxM3PerformanceMI35x, setUpClass, test_bench_minimax_m3
- 关键代码摘录:

```diff
diff -- test/registered/amd/perf/mi35x/test_minimax_m3_perf_mi35x.py
@@ -0,0 +1,151 @@
+"""MI35x nightly performance benchmark for MiniMax-M3-MXFP8 (4-GPU, TP=4).
+Benchmarks MiniMaxAI/MiniMax-M3-MXFP8 with the same TP=4 recipe the MI35x
+accuracy test validated (aiter attention, fp8 e4m3 KV, block-fp8 linear path,
+quick INT4 all-reduce), so a throughput regression cannot be confused with a
+configuration difference. MI35x (gfx950 / CDNA4) has hardware MX-scaled matmul,
+so the MXFP8 MoE weights are served natively.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/perf/mi35x/test_minimax_m3_perf_mi35x.py` added +151/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/perf/mi35x/test_minimax_m3_perf_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20031 - fix(minimax): support loading merged expert weights (w13) for awq

- 链接: https://github.com/sgl-project/sglang/pull/20031
- 状态/时间: closed / 2026-08-25
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+203/-9，可读补丁 236 行。

- `tests/registered/models/test_minimax_m2_weights.py` added +145/-0 (145 lines); hunks: -0,0 +1,145; symbols: TestMiniMaxM2WeightLoading, setUp, test_load_weights_merged_w13
- `python/sglang/srt/models/minimax_m2.py` modified +58/-9 (67 lines); hunks: -1058,6 +1058,14 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; -1112,7 +1120,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; symbols: load_weights

```diff
diff -- tests/registered/models/test_minimax_m2_weights.py
@@ -0,0 +1,145 @@
+import unittest
+from unittest.mock import MagicMock, patch
+import torch
+from transformers import PretrainedConfig
+from sglang.srt.models.minimax_m2 import MiniMaxM2ForCausalLM
+class TestMiniMaxM2WeightLoading(unittest.TestCase):
diff -- python/sglang/srt/models/minimax_m2.py
@@ -1058,6 +1058,14 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+        expert_params_mapping_fused = FusedMoE.make_expert_params_mapping_fused(
+            ckpt_gate_up_proj_name="w13",
+            ckpt_down_proj_name="w2",
+            ckpt_gate_up_proj_bias_name="w13_bias",
+            ckpt_down_proj_bias_name="w2_bias",
+            num_experts=self.config.num_local_experts,
```

### PR #35290 - [XPU] Lazily import tvm_ffi-dependent all_reduce kernel in minimax_m2

- 链接: https://github.com/sgl-project/sglang/pull/35290
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m2.py`；关联提交 `9cee0a31d1a7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+8/-4，可读 patch 33 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_m2.py` modified +8/-4 (12 lines); hunks: -27,10 +27,6; -103,6 +99,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m2.py` modified +8/-4 (12 lines); hunks: -27,10 +27,6; -103,6 +99,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -27,10 +27,6 @@
-from sglang.kernels.ops.communication.all_reduce import (
-    fused_parallel_qknorm,
-    get_fused_parallel_qknorm_max_occupancy,
-)
@@ -103,6 +99,7 @@
+    is_xpu,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_m2.py` modified +8/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22934 - Minimax eplb bugfix

- 链接: https://github.com/sgl-project/sglang/pull/22934
- 状态/时间: closed / 2026-08-29
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+25/-0，可读补丁 53 行。

- `python/sglang/srt/models/minimax_m2.py` modified +25/-0 (25 lines); hunks: -66,6 +66,7; -88,6 +89,7; symbols: op_output, get_moe_weights, MiniMaxM2Attention, __init__

```diff
diff -- python/sglang/srt/models/minimax_m2.py
@@ -66,6 +66,7 @@
+from sglang.srt.layers.moe.utils import filter_moe_weight_param_global_expert
@@ -88,6 +89,7 @@
+    LazyValue,
@@ -683,6 +685,16 @@ def op_output(self, state):
+    def get_moe_weights(self):
+        return [
```

### PR #23301 - [sgl] Stream MiniMax M2 string parameters token-by-token

- 链接: https://github.com/sgl-project/sglang/pull/23301
- 状态/时间: closed / 2026-08-29
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+332/-280，可读补丁 742 行。

- `python/sglang/srt/function_call/minimax_m2.py` modified +332/-280 (612 lines); hunks: -13,6 +13,11; -24,6 +29,9 @@ class MinimaxM2Detector(BaseFormatDetector):; symbols: MinimaxM2Detector, __init__

```diff
diff -- python/sglang/srt/function_call/minimax_m2.py
@@ -13,6 +13,11 @@
+_PARAM_END_TAG = "</parameter>"
+_PARAM_END_TAG_LEN = len(_PARAM_END_TAG)
+# Hold back this many chars while streaming to avoid emitting a partial end tag
+_STREAM_HOLD_BACK = _PARAM_END_TAG_LEN - 1  # 11
@@ -24,6 +29,9 @@ class MinimaxM2Detector(BaseFormatDetector):
+    String-typed parameters are streamed token-by-token.
```

### PR #36527 - MiniMax-M3: share the sparse index top-k across layers and reuse the decode top-k buffer

- 链接: https://github.com/sgl-project/sglang/pull/36527
- 状态/时间: merged / 2026-09-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`；关联提交 `a25bbca8edfa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+318/-88，可读 patch 571 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +109/-61 (170 lines); hunks: -73,9 +73,18 @@ def minimax_sparse_prefill(; -88,42 +97,52 @@ def minimax_sparse_prefill(; symbols: minimax_sparse_prefill, minimax_sparse_decode，涉及 `minimax_sparse_prefill, minimax_sparse_decode`；`python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +154/-15 (169 lines); hunks: -19,14 +19,15; -147,6 +148,12 @@ def __init__(self, runner: ModelRunner):; symbols: __init__, init_forward_metadata_out_graph, forward_extend，涉及 `__init__, init_forward_metadata_out_graph, forward_extend`；`python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +47/-12 (59 lines); hunks: -18,29 +18,63; -228,6 +262,7 @@ def _decode_score_kernel(; symbols: _prune_decode_configs, _decode_score_block_n, _decode_score_kernel, _decode_score_attn_kernel，涉及 `_prune_decode_configs, _decode_score_block_n, _decode_score_kernel`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +109/-61 (170 lines); hunks: -73,9 +73,18 @@ def minimax_sparse_prefill(; -88,42 +97,52 @@ def minimax_sparse_prefill(; symbols: minimax_sparse_prefill, minimax_sparse_decode
  - `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +154/-15 (169 lines); hunks: -19,14 +19,15; -147,6 +148,12 @@ def __init__(self, runner: ModelRunner):; symbols: __init__, init_forward_metadata_out_graph, forward_extend
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +47/-12 (59 lines); hunks: -18,29 +18,63; -228,6 +262,7 @@ def _decode_score_kernel(; symbols: _prune_decode_configs, _decode_score_block_n, _decode_score_kernel, _decode_score_attn_kernel
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py
@@ -73,9 +73,18 @@ def minimax_sparse_prefill(
+    cached_topk_idx: Optional[torch.Tensor] = None,
+    return_topk_idx: bool = False,
+    Index cache: when ``cached_topk_idx`` is given, skip Step 1
+    (the flash-index attention + top-k selection) and reuse the provided top-k
+    indices for Step 3's sparse attention. When ``return_topk_idx`` is True, the
+    reduced top-k tensor is returned as a third element so the caller can cache
diff -- python/sglang/srt/layers/attention/minimax_sparse_backend.py
@@ -19,14 +19,15 @@
+from sglang.srt.layers.moe.utils import is_tbo_enabled
-from sglang.srt.utils import is_npu
+from sglang.srt.utils import is_gfx95_supported, is_hip, is_npu
@@ -147,6 +148,12 @@ def __init__(self, runner: ModelRunner):
+        # (owning ForwardBatch, cu_seqlens, seq_lens, prefix_lens, cu_seqblocks_q,
+        # max_seqblock_q, all_seqblock_q). The owner is part of the key because one
diff -- python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py
@@ -18,29 +18,63 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +109/-61; `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +154/-15; `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +47/-12
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `python/sglang/srt/environ.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36557 - MiniMax-M3: Triton split-K router GEMV with in-kernel fixup

- 链接: https://github.com/sgl-project/sglang/pull/36557
- 状态/时间: merged / 2026-09-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`；关联提交 `5177a3ec0854`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+189/-0，可读 patch 213 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_m3.py` modified +14/-0 (14 lines); hunks: -91,6 +91,7; -101,8 +102,17; symbols: forward_deepep, _compute_router_logits，涉及 `forward_deepep, _compute_router_logits`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +14/-0 (14 lines); hunks: -91,6 +91,7; -101,8 +102,17; symbols: forward_deepep, _compute_router_logits
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -91,6 +91,7 @@
+    is_gfx95_supported,
@@ -101,8 +102,17 @@
+_is_gfx95_supported = _is_hip and is_gfx95_supported()
+if _is_gfx95_supported:
+    from sglang.kernels.ops.gemm.router_gemv import (
+        router_gemv,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +14/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/gemm/router_gemv.py`, `python/sglang/srt/models/minimax_m3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37254 - [AMD] Fix Quark load of MiniMax-M3 MXFP4 index_qkv_proj

- 链接: https://github.com/sgl-project/sglang/pull/37254
- 状态/时间: merged / 2026-09-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py`；关联提交 `7c195b915162`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+54/-3，可读 patch 81 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_m3.py` modified +2/-1 (3 lines); hunks: -1559,7 +1559,8 @@ class MiniMaxM3SparseForCausalLM(nn.Module):; symbols: MiniMaxM3SparseForCausalLM，涉及 `MiniMaxM3SparseForCausalLM`；`python/sglang/srt/models/minimax_m3_vl.py` modified +2/-1 (3 lines); hunks: -63,7 +63,8 @@ class MiniMaxM3SparseForConditionalGeneration(nn.Module):; symbols: MiniMaxM3SparseForConditionalGeneration，涉及 `MiniMaxM3SparseForConditionalGeneration`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +2/-1 (3 lines); hunks: -1559,7 +1559,8 @@ class MiniMaxM3SparseForCausalLM(nn.Module):; symbols: MiniMaxM3SparseForCausalLM
  - `python/sglang/srt/models/minimax_m3_vl.py` modified +2/-1 (3 lines); hunks: -63,7 +63,8 @@ class MiniMaxM3SparseForConditionalGeneration(nn.Module):; symbols: MiniMaxM3SparseForConditionalGeneration
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -1559,7 +1559,8 @@ class MiniMaxM3SparseForCausalLM(nn.Module):
-        "index_qkv_proj": ["index_q_proj", "index_k_proj", "index_v_proj"],
+        # no index_v_proj in the M3 checkpoint
+        "index_qkv_proj": ["index_q_proj", "index_k_proj"],
diff -- python/sglang/srt/models/minimax_m3_vl.py
@@ -63,7 +63,8 @@ class MiniMaxM3SparseForConditionalGeneration(nn.Module):
-        "index_qkv_proj": ["index_q_proj", "index_k_proj", "index_v_proj"],
+        # no index_v_proj in the M3 checkpoint
+        "index_qkv_proj": ["index_q_proj", "index_k_proj"],
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +2/-1; `python/sglang/srt/models/minimax_m3_vl.py` modified +2/-1
- 验证与风险: diff 自带测试面 `test/registered/unit/layers/quantization/test_quark_utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36576 - MiniMax-M3: allow shared-experts fusion on ROCm gfx942 and newer

- 链接: https://github.com/sgl-project/sglang/pull/36576
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py`；关联提交 `241a5b982373`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+21/-7，可读 patch 67 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_m3_vl.py` modified +15/-4 (19 lines); hunks: -47,13 +47,22; -152,10 +161,12 @@ def shared_experts_fusion_disable_reason(cls, hf_config, q...; symbols: shared_experts_fusion_disable_reason，涉及 `shared_experts_fusion_disable_reason`；`python/sglang/srt/models/minimax_m3.py` modified +4/-2 (6 lines); hunks: -1612,10 +1612,12 @@ def shared_experts_fusion_disable_reason(cls, hf_config,...; symbols: shared_experts_fusion_disable_reason，涉及 `shared_experts_fusion_disable_reason`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3_vl.py` modified +15/-4 (19 lines); hunks: -47,13 +47,22; -152,10 +161,12 @@ def shared_experts_fusion_disable_reason(cls, hf_config, q...; symbols: shared_experts_fusion_disable_reason
  - `python/sglang/srt/models/minimax_m3.py` modified +4/-2 (6 lines); hunks: -1612,10 +1612,12 @@ def shared_experts_fusion_disable_reason(cls, hf_config,...; symbols: shared_experts_fusion_disable_reason
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3_vl.py
@@ -47,13 +47,22 @@
-from sglang.srt.utils import add_prefix, get_device_sm, is_cuda, log_info_on_rank0
+from sglang.srt.utils import (
+    add_prefix,
+    get_device_sm,
+    is_cuda,
+    is_gfx95_supported,
diff -- python/sglang/srt/models/minimax_m3.py
@@ -1612,10 +1612,12 @@ def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
-        if not _is_cuda:
-            return "Shared experts fusion currently requires CUDA devices."
+        if not (_is_cuda or _is_hip):
+            return "Shared experts fusion currently requires CUDA or ROCm devices."
+        if _is_hip and not _is_gfx95_supported:
+            return "Shared experts fusion on ROCm is validated on gfx950 only."
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_m3_vl.py` modified +15/-4; `python/sglang/srt/models/minimax_m3.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/moe/topk.py`, `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31446 - [HiSparse] Add MHA hisparse support for MiniMax M3

- 链接: https://github.com/sgl-project/sglang/pull/31446
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` 等 7 个文件；关联提交 `04c0913434c4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 27 个文件，+1017/-118，可读 patch 2089 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +44/-0 (44 lines); hunks: -116,6 +116,7 @@ def __init__(self, runner: ModelRunner):; -176,6 +177,18 @@ def __init__(self, runner: ModelRunner):; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +11/-2 (13 lines); hunks: -75,6 +75,7 @@ def minimax_sparse_prefill(; -146,7 +147,7 @@ def minimax_sparse_prefill(; symbols: minimax_sparse_prefill, minimax_sparse_decode，涉及 `minimax_sparse_prefill, minimax_sparse_decode`；`test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py` modified +58/-2 (60 lines); hunks: -1,14 +1,23; -26,10 +35,11 @@ def _make_k_only_pool(start_layer: int = 0) -> MiniMaxSparse...; symbols: _make_k_only_pool, TestMiniMaxSparsePoolPD，涉及 `_make_k_only_pool, TestMiniMaxSparsePoolPD`；`python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +27/-6 (33 lines); hunks: -23,6 +23,7; -43,6 +44,7 @@ def _gqa_share_sparse_decode_kernel(; symbols: _gqa_share_sparse_decode_kernel, flash_decode_with_gqa_share_sparse，涉及 `_gqa_share_sparse_decode_kernel, flash_decode_with_gqa_share_sparse`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +44/-0 (44 lines); hunks: -116,6 +116,7 @@ def __init__(self, runner: ModelRunner):; -176,6 +177,18 @@ def __init__(self, runner: ModelRunner):; symbols: __init__
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +11/-2 (13 lines); hunks: -75,6 +75,7 @@ def minimax_sparse_prefill(; -146,7 +147,7 @@ def minimax_sparse_prefill(; symbols: minimax_sparse_prefill, minimax_sparse_decode
  - `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py` modified +58/-2 (60 lines); hunks: -1,14 +1,23; -26,10 +35,11 @@ def _make_k_only_pool(start_layer: int = 0) -> MiniMaxSparse...; symbols: _make_k_only_pool, TestMiniMaxSparsePoolPD
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +27/-6 (33 lines); hunks: -23,6 +23,7; -43,6 +44,7 @@ def _gqa_share_sparse_decode_kernel(; symbols: _gqa_share_sparse_decode_kernel, flash_decode_with_gqa_share_sparse
  - `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py` modified +11/-0 (11 lines); hunks: -28,6 +28,7; -55,6 +56,7 @@ def _gqa_share_sparse_fwd_kernel(; symbols: _gqa_share_sparse_fwd_kernel, flash_prefill_with_gqa_share_sparse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_backend.py
@@ -116,6 +116,7 @@ def __init__(self, runner: ModelRunner):
+        self.hisparse_coordinator = runner.hisparse_coordinator
@@ -176,6 +177,18 @@ def __init__(self, runner: ModelRunner):
+        if self.hisparse_coordinator is not None:
+            selected_tokens = self.topk_blocks * self.block_size_k
+            assert selected_tokens <= self.hisparse_coordinator.device_buffer_size, (
+                f"MiniMax M3 selects {selected_tokens} sparse-attention tokens, "
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py
@@ -75,6 +75,7 @@ def minimax_sparse_prefill(
+    loc_mapping: Optional[torch.Tensor] = None,
@@ -146,7 +147,7 @@ def minimax_sparse_prefill(
-    if use_msa and sink is None:
+    if use_msa and sink is None and loc_mapping is None:
@@ -188,6 +189,7 @@ def minimax_sparse_prefill(
+                loc_mapping=loc_mapping,
diff -- test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py
@@ -1,14 +1,23 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +44/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +11/-2; `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +27/-6; `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py` modified +11/-0
  - tests: `test/registered/unit/mem_cache/test_minimax_sparse_pool_pd_unit.py` modified +58/-2; `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py` modified +8/-3
  - docs: `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +1/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/kvcache/test_hisparse.py`, `test/registered/unit/disaggregation/test_minimax_sparse_disagg_state_kv_args.py`, `test/registered/unit/disaggregation/test_mooncake_transfer_batching.py`, `test/registered/unit/mem_cache/test_hisparse_allocator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36546 - MiniMax-M3: run the sparse prefill main attention through AITER Gluon paged attention

- 链接: https://github.com/sgl-project/sglang/pull/36546
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/gluon_prefill.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`；关联提交 `4fa2c9c1de7b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+966/-122，可读 patch 1244 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_ops/gluon_prefill.py` added +492/-0 (492 lines); hunks: -0,0 +1,492; symbols: GluonPrefillUnavailableError, _gather_nhd_to_shuffle_kernel, _get_scratch, _gather_context_to_shuffle，涉及 `GluonPrefillUnavailableError, _gather_nhd_to_shuffle_kernel, _get_scratch`；`python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +72/-5 (77 lines); hunks: -19,9 +19,14; -35,6 +40,18 @@ def _warn_msa_fallback(err: Exception) -> None:; symbols: _warn_msa_fallback, _warn_gluon_fallback, minimax_sparse_prefill，涉及 `_warn_msa_fallback, _warn_gluon_fallback, minimax_sparse_prefill`；`python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +2/-0 (2 lines); hunks: -1570,6 +1570,7 @@ def forward_extend(; -1579,6 +1580,7 @@ def forward_extend(; symbols: forward_extend，涉及 `forward_extend`；`python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py` modified +230/-45 (275 lines); hunks: -6,6 +6,8; -16,6 +18,9; symbols: _topk_index_kernel, _index_block_score_only_kernel, flash_prefill_with_topk_index，涉及 `_topk_index_kernel, _index_block_score_only_kernel, flash_prefill_with_topk_index`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/gluon_prefill.py` added +492/-0 (492 lines); hunks: -0,0 +1,492; symbols: GluonPrefillUnavailableError, _gather_nhd_to_shuffle_kernel, _get_scratch, _gather_context_to_shuffle
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +72/-5 (77 lines); hunks: -19,9 +19,14; -35,6 +40,18 @@ def _warn_msa_fallback(err: Exception) -> None:; symbols: _warn_msa_fallback, _warn_gluon_fallback, minimax_sparse_prefill
  - `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +2/-0 (2 lines); hunks: -1570,6 +1570,7 @@ def forward_extend(; -1579,6 +1580,7 @@ def forward_extend(; symbols: forward_extend
  - `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py` modified +230/-45 (275 lines); hunks: -6,6 +6,8; -16,6 +18,9; symbols: _topk_index_kernel, _index_block_score_only_kernel, flash_prefill_with_topk_index
  - `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py` modified +167/-72 (239 lines); hunks: -6,6 +6,8; -15,6 +17,11; symbols: _sparse_subk, _gqa_share_sparse_fwd_kernel, flash_prefill_with_gqa_share_sparse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/gluon_prefill.py
@@ -0,0 +1,492 @@
+# Copyright 2025 SGLang Team
+# Ported from
+# https://github.com/alexsun07/sglang/blob/191624ff8a6d8e9fc31b9363d2138c16db66f124/python/sglang/srt/layers/attention/minimax_sparse_ops/atom_prefill.py
+"""MiniMax-M3 sparse prefill using AITER's Gluon paged attention.
+The main KV pool remains NHD ``[max_slots, 1, head_dim]``. Each request's
+context is gathered into persistent SHUFFLE 5D scratch pages:
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py
@@ -19,9 +19,14 @@
+from sglang.srt.environ import envs
+from sglang.srt.utils import is_gfx95_supported, is_hip
+_use_aiter_gfx95 = envs.SGLANG_USE_AITER.get() and is_hip() and is_gfx95_supported()
+_gluon_fallback_warned = False
@@ -35,6 +40,18 @@ def _warn_msa_fallback(err: Exception) -> None:
+def _warn_gluon_fallback(msg: str) -> None:
diff -- python/sglang/srt/layers/attention/minimax_sparse_backend.py
@@ -1570,6 +1570,7 @@ def forward_extend(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/gluon_prefill.py` added +492/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +72/-5; `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +2/-0; `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py` modified +230/-45; `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py` modified +167/-72
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py`, `python/sglang/srt/environ.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36560 - MiniMax-M3: wave64 histogram-select decode top-k, and raise kMaxNumBlocks for CUDA graphs

- 链接: https://github.com/sgl-project/sglang/pull/36560
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh`, `python/sglang/kernels/ops/attention/minimax_decode_topk.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `test/registered/kernels/ops/attention/test_minimax_decode_topk.py`；关联提交 `f2a1366584e1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+378/-18，可读 patch 548 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +362/-16 (378 lines); hunks: -29,17 +29,34 @@ namespace sglang {; -50,14 +67,268 @@ struct TopKTrait {；`python/sglang/kernels/ops/attention/minimax_decode_topk.py` modified +9/-0 (9 lines); hunks: -29,6 +29,9; -59,6 +62,9 @@ def minimax_decode_topk(; symbols: _jit_module, minimax_decode_topk, minimax_decode_topk_page_table，涉及 `_jit_module, minimax_decode_topk, minimax_decode_topk_page_table`；`python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +4/-1 (5 lines); hunks: -18,6 +18,9; -896,7 +899,7 @@ def flash_decode_with_topk_idx(; symbols: _prune_decode_configs, flash_decode_with_topk_idx，涉及 `_prune_decode_configs, flash_decode_with_topk_idx`；`test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +3/-1 (4 lines); hunks: -64,7 +64,9 @@ def _check_contract(out, seq_lens, block_size, topk, S):; symbols: _check_contract, test_decode_topk_distinct，涉及 `_check_contract, test_decode_topk_distinct`。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +362/-16 (378 lines); hunks: -29,17 +29,34 @@ namespace sglang {; -50,14 +67,268 @@ struct TopKTrait {
  - `python/sglang/kernels/ops/attention/minimax_decode_topk.py` modified +9/-0 (9 lines); hunks: -29,6 +29,9; -59,6 +62,9 @@ def minimax_decode_topk(; symbols: _jit_module, minimax_decode_topk, minimax_decode_topk_page_table
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +4/-1 (5 lines); hunks: -18,6 +18,9; -896,7 +899,7 @@ def flash_decode_with_topk_idx(; symbols: _prune_decode_configs, flash_decode_with_topk_idx
  - `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +3/-1 (4 lines); hunks: -64,7 +64,9 @@ def _check_contract(out, seq_lens, block_size, topk, S):; symbols: _check_contract, test_decode_topk_distinct
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh
@@ -29,17 +29,34 @@ namespace sglang {
-struct TopKTrait {
+//
+// On ROCm every regime is replaced by rocm_hist_select over a packed
+// (score, ~id) u64 total order: one coarse histogram round (256 bins for
+// n <= 1024, else 2048), 11-bit refine rounds while > kRocmCap candidates
+// remain, then a wave-0 bitonic-sort finish.
diff -- python/sglang/kernels/ops/attention/minimax_decode_topk.py
@@ -29,6 +29,9 @@
+# Must match TopKTrait::kMaxNumBlocks in minimax_decode_topk.cuh.
+_MAX_NUM_BLOCKS = 16384 if torch.version.hip else 4096
@@ -59,6 +62,9 @@ def minimax_decode_topk(
+    assert max_seqblock <= _MAX_NUM_BLOCKS, (
+        f"max_seqblock={max_seqblock} exceeds kMaxNumBlocks={_MAX_NUM_BLOCKS}"
+    )
diff -- python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py
@@ -18,6 +18,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +362/-16; `python/sglang/kernels/ops/attention/minimax_decode_topk.py` modified +9/-0; `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +4/-1
  - tests: `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +3/-1
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_minimax_decode_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36549 - MiniMax-M3: allocate the lightning-indexer K cache in fp8 on gfx95

- 链接: https://github.com/sgl-project/sglang/pull/36549
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py`；关联提交 `ec75d3d30f02`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+46/-11，可读 patch 134 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` modified +6/-1 (7 lines); hunks: -556,7 +556,12 @@ def _sparse_qk_index_gemma_rmsnorm_rope_cache_kernel(; symbols: _sparse_qk_index_gemma_rmsnorm_rope_cache_kernel, sparse_qk_index_gemma_rmsnorm_rope_cache，涉及 `_sparse_qk_index_gemma_rmsnorm_rope_cache_kernel, sparse_qk_index_gemma_rmsnorm_rope_cache`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` modified +6/-1 (7 lines); hunks: -556,7 +556,12 @@ def _sparse_qk_index_gemma_rmsnorm_rope_cache_kernel(; symbols: _sparse_qk_index_gemma_rmsnorm_rope_cache_kernel, sparse_qk_index_gemma_rmsnorm_rope_cache
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py
@@ -556,7 +556,12 @@ def _sparse_qk_index_gemma_rmsnorm_rope_cache_kernel(
-    tl.store(idx_cache_base, out_typed, mask=mask & is_idx_k)
+    # cast fp32 straight to the cache dtype (fp8 on gfx95) to avoid rounding twice via bf16
+    tl.store(
+        idx_cache_base,
+        out.to(idx_k_cache_ptr.dtype.element_ty),
+        mask=mask & is_idx_k,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` modified +6/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py`, `python/sglang/srt/environ.py`, `python/sglang/srt/mem_cache/kv_cache_configurator.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41198 - [Refactor] Move Step-3.5, GLM5-Next, Dots3, MiniMax-M3 and Qwen3.5 onto ffn_exit

- 链接: https://github.com/sgl-project/sglang/pull/41198
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`；关联提交 `b7f6d04a9af1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+50/-219，可读 patch 402 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_m3.py` modified +9/-31 (40 lines); hunks: -39,7 +39,6; -1395,36 +1394,15 @@ def forward(; symbols: forward, MiniMaxM3Model，涉及 `forward, MiniMaxM3Model`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +9/-31 (40 lines); hunks: -39,7 +39,6; -1395,36 +1394,15 @@ def forward(; symbols: forward, MiniMaxM3Model
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -39,7 +39,6 @@
-    UnreducedOutput,
@@ -1395,36 +1394,15 @@ def forward(
-        should_allreduce_fusion = (
-            self.layer_communicator.should_fuse_mlp_allreduce_with_next_layer(
-                forward_batch
-            )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +9/-31
- 验证与风险: diff 自带测试面 `test/registered/unit/models/test_step3p5_dense_reduce_scatter.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41497 - [AMD] Fix MiniMax-M3 EAGLE3 verification on ROCm

- 链接: https://github.com/sgl-project/sglang/pull/41497
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `test/registered/amd/test_minimax_rocm_verify.py`；关联提交 `0148d9a2fd0f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+186/-2，可读 patch 253 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +59/-2 (61 lines); hunks: -1,5 +1,6; -115,6 +116,7 @@ class MiniMaxSparseAttnBackend(AttentionBackend):; symbols: MiniMaxSparseAttnBackend, __init__, init_forward_metadata_out_graph，涉及 `MiniMaxSparseAttnBackend, __init__, init_forward_metadata_out_graph`；`test/registered/amd/test_minimax_rocm_verify.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: TestMiniMaxROCmVerify, setUp, decode, run_verify，涉及 `TestMiniMaxROCmVerify, setUp, decode`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +59/-2 (61 lines); hunks: -1,5 +1,6; -115,6 +116,7 @@ class MiniMaxSparseAttnBackend(AttentionBackend):; symbols: MiniMaxSparseAttnBackend, __init__, init_forward_metadata_out_graph
  - `test/registered/amd/test_minimax_rocm_verify.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: TestMiniMaxROCmVerify, setUp, decode, run_verify
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_backend.py
@@ -1,5 +1,6 @@
+import copy
@@ -115,6 +116,7 @@ class MiniMaxSparseAttnBackend(AttentionBackend):
+        self.is_hip = is_hip()
@@ -159,6 +161,7 @@ def __init__(self, runner: ModelRunner):
+        self._linear_verify_meta: Optional[SimpleNamespace] = None
@@ -274,6 +277,12 @@ def __init__(self, runner: ModelRunner):
diff -- test/registered/amd/test_minimax_rocm_verify.py
@@ -0,0 +1,127 @@
+"""Causal verify metadata and routing with no ordinary prefill metadata."""
+import unittest
+from types import SimpleNamespace
+import torch
+from sglang.test.ci.ci_register import register_amd_ci
+register_amd_ci(est_time=15, suite="stage-b-test-1-gpu-small-amd")
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +59/-2
  - tests: `test/registered/amd/test_minimax_rocm_verify.py` added +127/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/test_minimax_rocm_verify.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41488 - [AMD] Add opt-in MiniMax-M3 TP4 indexer context partitioning

- 链接: https://github.com/sgl-project/sglang/pull/41488
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py`, `python/sglang/srt/layers/attention/minimax_sparse_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `test/registered/amd/test_minimax_indexer_cp.py` 等 6 个文件；关联提交 `b69a5f296ae7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+686/-0，可读 patch 725 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: unsupported_reason, draft_is_chain_layout, make_indexer_cp, MiniMaxIndexerCP，涉及 `unsupported_reason, draft_is_chain_layout, make_indexer_cp`；`test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` added +61/-0 (61 lines); hunks: -0,0 +1,61; symbols: TestMiniMaxIndexerCPGate, test_only_validated_draft_layouts_enable_cp，涉及 `TestMiniMaxIndexerCPGate, test_only_validated_draft_layouts_enable_cp`；`python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +26/-0 (26 lines); hunks: -326,6 +326,7 @@ def minimax_sparse_decode(; -338,6 +339,31 @@ def minimax_sparse_decode(; symbols: minimax_sparse_decode，涉及 `minimax_sparse_decode`；`python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +7/-0 (7 lines); hunks: -339,6 +339,12 @@ def __init__(self, runner: ModelRunner):; -1836,6 +1842,7 @@ def hisparse_swap_in_fn(topk_idx):; symbols: __init__, hisparse_swap_in_fn，涉及 `__init__, hisparse_swap_in_fn`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: unsupported_reason, draft_is_chain_layout, make_indexer_cp, MiniMaxIndexerCP
  - `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` added +61/-0 (61 lines); hunks: -0,0 +1,61; symbols: TestMiniMaxIndexerCPGate, test_only_validated_draft_layouts_enable_cp
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +26/-0 (26 lines); hunks: -326,6 +326,7 @@ def minimax_sparse_decode(; -338,6 +339,31 @@ def minimax_sparse_decode(; symbols: minimax_sparse_decode
  - `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +7/-0 (7 lines); hunks: -339,6 +339,12 @@ def __init__(self, runner: ModelRunner):; -1836,6 +1842,7 @@ def hisparse_swap_in_fn(topk_idx):; symbols: __init__, hisparse_swap_in_fn
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py` added +270/-0 (270 lines); hunks: -0,0 +1,270; symbols: _score_shard, _pack, _local_candidates, _merge_candidates
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py
@@ -0,0 +1,201 @@
+"""Opt-in, decode-only context partitioning of MiniMax's replicated index K.
+This first implementation gathers the existing post-RoPE index queries rather
+than changing checkpoint loading or fused projections. Both gathers go through
+SGLang's communicator so AITER registration and graph capture remain owned by
+the runtime. Communication cost must be included in performance comparisons.
+"""
diff -- test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py
@@ -0,0 +1,61 @@
+import unittest
+from sglang.srt.layers.attention.minimax_sparse_ops.indexer_cp import (
+    draft_is_chain_layout,
+    unsupported_reason,
+)
+from sglang.test.ci.ci_register import register_cpu_ci
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py
@@ -326,6 +326,7 @@ def minimax_sparse_decode(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` added +201/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +26/-0; `python/sglang/srt/layers/attention/minimax_sparse_backend.py` modified +7/-0; `python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py` added +270/-0
  - tests: `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` added +61/-0; `test/registered/amd/test_minimax_indexer_cp.py` added +118/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/test_minimax_indexer_cp.py`, `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #35357 - [AMD] MiniMax-M3: fuse sparse QK norm, RoPE and cache writes with AITER

- 链接: https://github.com/sgl-project/sglang/pull/35357
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`；关联提交 `ff219e159e65`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+192/-0，可读 patch 227 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_m3.py` modified +188/-0 (188 lines); hunks: -150,6 +150,17; -794,6 +805,23 @@ def __init__(; symbols: __init__, _can_use_rocm_qk_norm_rope, _get_sparse_kv_pool, _get_aiter_cos_sin_cache，涉及 `__init__, _can_use_rocm_qk_norm_rope, _get_sparse_kv_pool`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +188/-0 (188 lines); hunks: -150,6 +150,17; -794,6 +805,23 @@ def __init__(; symbols: __init__, _can_use_rocm_qk_norm_rope, _get_sparse_kv_pool, _get_aiter_cos_sin_cache
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -150,6 +150,17 @@
+_aiter = None
+_has_aiter_fused_qknorm = False
+if _is_hip and envs.SGLANG_USE_AITER.get():
+    try:
+        import aiter as _aiter
+        _has_aiter_fused_qknorm = hasattr(_aiter, "fused_qknorm_idxrqknorm")
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +188/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/environ.py`, `python/sglang/srt/models/minimax_m3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41707 - [AMD] Use AITER ASM prefill for MiniMax-M3 HD128 attention

- 链接: https://github.com/sgl-project/sglang/pull/41707
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/test_minimax_hd128_asm_prefill.py`；关联提交 `71dc292b9702`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+211/-0，可读 patch 226 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/test_minimax_hd128_asm_prefill.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: TestMiniMaxHD128AsmPrefill, setUpClass, exercise, test_first_chunk_reads_fp8_pool，涉及 `TestMiniMaxHD128AsmPrefill, setUpClass, exercise`；`python/sglang/srt/layers/attention/aiter_backend.py` modified +52/-0 (52 lines); hunks: -3613,6 +3613,58 @@ def forward_extend(; symbols: forward_extend，涉及 `forward_extend`；`python/sglang/srt/environ.py` modified +2/-0 (2 lines); hunks: -576,6 +576,8 @@ class Envs:; symbols: Envs，涉及 `Envs`。
- 代码 diff 细节:
  - `test/registered/amd/test_minimax_hd128_asm_prefill.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: TestMiniMaxHD128AsmPrefill, setUpClass, exercise, test_first_chunk_reads_fp8_pool
  - `python/sglang/srt/layers/attention/aiter_backend.py` modified +52/-0 (52 lines); hunks: -3613,6 +3613,58 @@ def forward_extend(; symbols: forward_extend
  - `python/sglang/srt/environ.py` modified +2/-0 (2 lines); hunks: -576,6 +576,8 @@ class Envs:; symbols: Envs
- 关键代码摘录:

```diff
diff -- test/registered/amd/test_minimax_hd128_asm_prefill.py
@@ -0,0 +1,157 @@
+"""Exercise the SGLang HD128 route with quantized KV and non-unit scales."""
+import os
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
diff -- python/sglang/srt/layers/attention/aiter_backend.py
@@ -3613,6 +3613,58 @@ def forward_extend(
+            if (
+                envs.SGLANG_AITER_ASM_PREFILL_HD128.get()
+                and is_gfx95_supported()
+                and forward_batch.forward_mode.is_extend()
+                and not layer.is_cross_attention
+                and window_size == (-1, -1)
diff -- python/sglang/srt/environ.py
@@ -576,6 +576,8 @@ class Envs:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/test_minimax_hd128_asm_prefill.py` added +157/-0
  - runtime: `python/sglang/srt/layers/attention/aiter_backend.py` modified +52/-0; `python/sglang/srt/environ.py` modified +2/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/test_minimax_hd128_asm_prefill.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38615 - [MiniMax-M3] Instantiate the decode block top-k in register buckets

- 链接: https://github.com/sgl-project/sglang/pull/38615
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh`, `python/sglang/kernels/ops/attention/minimax_decode_topk.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `test/registered/kernels/ops/attention/test_minimax_decode_topk.py`, `test/registered/kernels/ops/attention/test_minimax_decode_topk_page_table.py`；关联提交 `6e6ccb26f265`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+155/-47，可读 patch 329 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +88/-38 (126 lines); hunks: -42,10 +42,11 @@ struct TopKTraitImpl {; -301,6 +302,9 @@ struct TopKTraitImpl {；`test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +52/-4 (56 lines); hunks: -9,7 +9,10; -64,9 +67,7 @@ def _check_contract(out, seq_lens, block_size, topk, S):; symbols: _check_contract, test_decode_topk_distinct, test_decode_topk_small_num_blocks, test_decode_topk_register_buckets，涉及 `_check_contract, test_decode_topk_distinct, test_decode_topk_small_num_blocks`；`test/registered/kernels/ops/attention/test_minimax_decode_topk_page_table.py` modified +11/-2 (13 lines); hunks: -57,7 +57,7 @@ def _effective_kv_from_selection(ti, seq_lens, block):; -119,7 +119,16 @@ def test_fused_page_table_matches_custom(bs, seq_len, nqh):; symbols: _effective_kv_from_selection, test_fused_page_table_matches_custom, test_dp_flattened_page_table，涉及 `_effective_kv_from_selection, test_fused_page_table_matches_custom, test_dp_flattened_page_table`；`python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +3/-2 (5 lines); hunks: -18,8 +18,9; symbols: _prune_decode_configs，涉及 `_prune_decode_configs`。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +88/-38 (126 lines); hunks: -42,10 +42,11 @@ struct TopKTraitImpl {; -301,6 +302,9 @@ struct TopKTraitImpl {
  - `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +52/-4 (56 lines); hunks: -9,7 +9,10; -64,9 +67,7 @@ def _check_contract(out, seq_lens, block_size, topk, S):; symbols: _check_contract, test_decode_topk_distinct, test_decode_topk_small_num_blocks, test_decode_topk_register_buckets
  - `test/registered/kernels/ops/attention/test_minimax_decode_topk_page_table.py` modified +11/-2 (13 lines); hunks: -57,7 +57,7 @@ def _effective_kv_from_selection(ti, seq_lens, block):; -119,7 +119,16 @@ def test_fused_page_table_matches_custom(bs, seq_len, nqh):; symbols: _effective_kv_from_selection, test_fused_page_table_matches_custom, test_dp_flattened_page_table
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +3/-2 (5 lines); hunks: -18,8 +18,9; symbols: _prune_decode_configs
  - `python/sglang/kernels/ops/attention/minimax_decode_topk.py` modified +1/-1 (2 lines); hunks: -30,7 +30,7
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh
@@ -42,10 +42,11 @@ struct TopKTraitImpl {
-#ifdef USE_ROCM
-#else
-  static constexpr uint32_t kMaxNumBlocks = 4096;  // block topk
+#ifndef USE_ROCM
+  // Smallest register bucket for the multi-element radix path; the launchers
+  // instantiate larger ones on demand up to kMaxNumBlocks.
diff -- test/registered/kernels/ops/attention/test_minimax_decode_topk.py
@@ -9,7 +9,10 @@
-from sglang.kernels.ops.attention.minimax_decode_topk import minimax_decode_topk
+from sglang.kernels.ops.attention.minimax_decode_topk import (
+    _jit_module,
+    minimax_decode_topk,
+)
@@ -64,9 +67,7 @@ def _check_contract(out, seq_lens, block_size, topk, S):
diff -- test/registered/kernels/ops/attention/test_minimax_decode_topk_page_table.py
@@ -57,7 +57,7 @@ def _effective_kv_from_selection(ti, seq_lens, block):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +88/-38; `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +3/-2; `python/sglang/kernels/ops/attention/minimax_decode_topk.py` modified +1/-1
  - tests: `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +52/-4; `test/registered/kernels/ops/attention/test_minimax_decode_topk_page_table.py` modified +11/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_minimax_decode_topk.py`, `test/registered/kernels/ops/attention/test_minimax_decode_topk_page_table.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38841 - [MiniMax-M3] Decode: paged K/V tile loads and a tiny GEMM for the router projection

- 链接: https://github.com/sgl-project/sglang/pull/38841
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/models/minimax_m3.py`, `test/registered/kernels/ops/attention/test_minimax_sparse_decode_paged_tile.py`；关联提交 `11b1fb21de1c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+168/-1，可读 patch 253 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_m3.py` modified +24/-0 (24 lines); hunks: -88,6 +88,7; -117,6 +118,12; symbols: __init__, _compute_router_logits，涉及 `__init__, _compute_router_logits`；`python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +2/-0 (2 lines); hunks: -428,6 +428,7 @@ def minimax_sparse_decode(; -445,6 +446,7 @@ def minimax_sparse_decode(; symbols: minimax_sparse_decode，涉及 `minimax_sparse_decode`；`test/registered/kernels/ops/attention/test_minimax_sparse_decode_paged_tile.py` added +126/-0 (126 lines); hunks: -0,0 +1,126; symbols: _inputs, _decode, test_paged_tile_matches_slot_gather, test_hisparse_slots_override_paged_tile，涉及 `_inputs, _decode, test_paged_tile_matches_slot_gather`；`python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +16/-1 (17 lines); hunks: -88,6 +88,7 @@ def _gqa_share_sparse_decode_kernel(; -184,13 +185,22 @@ def _gqa_share_sparse_decode_kernel(; symbols: _gqa_share_sparse_decode_kernel, flash_decode_with_gqa_share_sparse，涉及 `_gqa_share_sparse_decode_kernel, flash_decode_with_gqa_share_sparse`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +24/-0 (24 lines); hunks: -88,6 +88,7; -117,6 +118,12; symbols: __init__, _compute_router_logits
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +2/-0 (2 lines); hunks: -428,6 +428,7 @@ def minimax_sparse_decode(; -445,6 +446,7 @@ def minimax_sparse_decode(; symbols: minimax_sparse_decode
  - `test/registered/kernels/ops/attention/test_minimax_sparse_decode_paged_tile.py` added +126/-0 (126 lines); hunks: -0,0 +1,126; symbols: _inputs, _decode, test_paged_tile_matches_slot_gather, test_hisparse_slots_override_paged_tile
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +16/-1 (17 lines); hunks: -88,6 +88,7 @@ def _gqa_share_sparse_decode_kernel(; -184,13 +185,22 @@ def _gqa_share_sparse_decode_kernel(; symbols: _gqa_share_sparse_decode_kernel, flash_decode_with_gqa_share_sparse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -88,6 +88,7 @@
+from sglang.srt.models.deepseek_common.utils import tiny_router_gemm_max_tokens
@@ -117,6 +118,12 @@
+# Import-time CUDA kernels would block processor imports on CPU CI.
+if _is_cuda:
+    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
+else:
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py
@@ -428,6 +428,7 @@ def minimax_sparse_decode(
+                    page_size=page_size,
@@ -445,6 +446,7 @@ def minimax_sparse_decode(
+                page_size=page_size,
diff -- test/registered/kernels/ops/attention/test_minimax_sparse_decode_paged_tile.py
@@ -0,0 +1,126 @@
+"""MiniMax-M3 sparse decode: a block inside one page loads from its first slot.
+These cases pin that this matches the slot gather on the allocator's page layout,
+that pages smaller than a block keep the gather, and that HiSparse slots win.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +24/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +2/-0; `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +16/-1
  - tests: `test/registered/kernels/ops/attention/test_minimax_sparse_decode_paged_tile.py` added +126/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_minimax_sparse_decode_paged_tile.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42772 - [AMD] Keep MiniMax decode-score tile at 128 tokens off gfx950

- 链接: https://github.com/sgl-project/sglang/pull/42772
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`；关联提交 `51f7ea84c794`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-3，可读 patch 22 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +5/-3 (8 lines); hunks: -7,7 +7,7; -38,8 +38,10 @@ def _prune_decode_configs(configs, named_args, **kwargs):; symbols: _prune_decode_configs, _decode_score_block_n，涉及 `_prune_decode_configs, _decode_score_block_n`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +5/-3 (8 lines); hunks: -7,7 +7,7; -38,8 +38,10 @@ def _prune_decode_configs(configs, named_args, **kwargs):; symbols: _prune_decode_configs, _decode_score_block_n
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py
@@ -7,7 +7,7 @@
-from sglang.srt.utils import is_xpu
+from sglang.srt.utils import is_gfx95_supported, is_xpu
@@ -38,8 +38,10 @@ def _prune_decode_configs(configs, named_args, **kwargs):
-    # gfx950 pick: 512 for tiny batches (few CTAs), else 128.
-    return max(512 if args["batch_size"] <= 4 else 128, args["block_size"])
+    # gfx950 pick: 512 for tiny batches (few CTAs), else 128. A 512-token bf16
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +5/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43259 - [AMD] Run the MiniMax indexer CP test on MI35X, not MI300

- 链接: https://github.com/sgl-project/sglang/pull/43259
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/test_minimax_indexer_cp.py`；关联提交 `70e82f7b731f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/test_minimax_indexer_cp.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7。
- 代码 diff 细节:
  - `test/registered/amd/test_minimax_indexer_cp.py` modified +1/-1 (2 lines); hunks: -6,7 +6,7
- 关键代码摘录:

```diff
diff -- test/registered/amd/test_minimax_indexer_cp.py
@@ -6,7 +6,7 @@
-register_amd_ci(est_time=20, suite="stage-b-test-1-gpu-small-amd")
+register_amd_ci(est_time=20, suite="stage-b-test-1-gpu-small-amd-mi35x")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/test_minimax_indexer_cp.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/test_minimax_indexer_cp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42614 - [AMD] MiniMax-M3 indexer CP: packed scoring for EAGLE verify rows

- 链接: https://github.com/sgl-project/sglang/pull/42614
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `test/registered/amd/test_minimax_indexer_cp.py`；关联提交 `6d8ddaf1d786`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+211/-7，可读 patch 335 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +2/-0 (2 lines); hunks: -162,6 +162,7 @@ def __call__(; -189,6 +190,7 @@ def __call__(; symbols: __call__，涉及 `__call__`；`python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +2/-0 (2 lines); hunks: -327,6 +327,7 @@ def minimax_sparse_decode(; -362,6 +363,7 @@ def minimax_sparse_decode(; symbols: minimax_sparse_decode，涉及 `minimax_sparse_decode`；`python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py` modified +142/-1 (143 lines); hunks: -9,6 +9,9; -92,6 +95,102 @@ def _score_shard(; symbols: _score_shard, _score_shard_packed, _pack, score_local_blocks，涉及 `_score_shard, _score_shard_packed, _pack`；`test/registered/amd/test_minimax_indexer_cp.py` modified +59/-6 (65 lines); hunks: -4,30 +4,46; -54,7 +70,7 @@ def _native_topk(q_head, cache, table, slots, lengths, max_len...; symbols: _inputs, _verify_rows, _native_topk, _cp_topk，涉及 `_inputs, _verify_rows, _native_topk`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +2/-0 (2 lines); hunks: -162,6 +162,7 @@ def __call__(; -189,6 +190,7 @@ def __call__(; symbols: __call__
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +2/-0 (2 lines); hunks: -327,6 +327,7 @@ def minimax_sparse_decode(; -362,6 +363,7 @@ def minimax_sparse_decode(; symbols: minimax_sparse_decode
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py` modified +142/-1 (143 lines); hunks: -9,6 +9,9; -92,6 +95,102 @@ def _score_shard(; symbols: _score_shard, _score_shard_packed, _pack, score_local_blocks
  - `test/registered/amd/test_minimax_indexer_cp.py` modified +59/-6 (65 lines); hunks: -4,30 +4,46; -54,7 +70,7 @@ def _native_topk(q_head, cache, table, slots, lengths, max_len...; symbols: _inputs, _verify_rows, _native_topk, _cp_topk
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py
@@ -162,6 +162,7 @@ def __call__(
+        packed_queries=1,
@@ -189,6 +190,7 @@ def __call__(
+            packed_queries=packed_queries,
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py
@@ -327,6 +327,7 @@ def minimax_sparse_decode(
+    packed_queries: int = 1,  # consecutive rows sharing one request (EAGLE verify)
@@ -362,6 +363,7 @@ def minimax_sparse_decode(
+            packed_queries=packed_queries,
diff -- python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py
@@ -9,6 +9,9 @@
+# Rows per scoring tile; unrelated to the selector's top-k, which is also 16.
+TILE_ROWS = 16
@@ -92,6 +95,102 @@ def _score_shard(
+@triton.jit
+def _score_shard_packed(
+    Q,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +2/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +2/-0; `python/sglang/kernels/ops/attention/minimax_sparse/decode/indexer_cp.py` modified +142/-1
  - tests: `test/registered/amd/test_minimax_indexer_cp.py` modified +59/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/test_minimax_indexer_cp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40120 - [Doc] [NPU] cookbook: add tested A2 deployment and A3 reference for MiniMax-M2.5

- 链接: https://github.com/sgl-project/sglang/pull/40120
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M2.5.mdx`, `docs/scripts/tests/minimax-m25-deployment.test.mjs`, `docs/src/snippets/autoregressive/minimax-m25-deployment.jsx`；关联提交 `cdbd47842269`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+967/-116，可读 patch 1276 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/MiniMax/MiniMax-M2.5.mdx` modified +473/-5 (478 lines); hunks: -1,5 +1,6; -23,7 +24,7 @@ For more details, please refer to the [official MiniMax-M2.5 a...；`docs/src/snippets/autoregressive/minimax-m25-deployment.jsx` modified +336/-101 (437 lines); hunks: -1,5 +1,10; -12,13 +17,22 @@ export const MiniMaxM25Deployment = () => {；`docs/scripts/tests/minimax-m25-deployment.test.mjs` added +156/-0 (156 lines); hunks: -0,0 +1,156。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M2.5.mdx` modified +473/-5 (478 lines); hunks: -1,5 +1,6; -23,7 +24,7 @@ For more details, please refer to the [official MiniMax-M2.5 a...
  - `docs/src/snippets/autoregressive/minimax-m25-deployment.jsx` modified +336/-101 (437 lines); hunks: -1,5 +1,10; -12,13 +17,22 @@ export const MiniMaxM25Deployment = () => {
  - `docs/scripts/tests/minimax-m25-deployment.test.mjs` added +156/-0 (156 lines); hunks: -0,0 +1,156
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/MiniMax/MiniMax-M2.5.mdx
@@ -1,5 +1,6 @@
+description: "Deploy MiniMax-M2.5 with SGLang on NVIDIA, AMD, or Ascend A2, with an Ascend A3 reference configuration."
@@ -23,7 +24,7 @@ For more details, please refer to the [official MiniMax-M2.5 announcement](https
-Please refer to the [official SGLang installation guide](../../../docs/get-started/install) for installation instructions.
+Please refer to the [official SGLang installation guide](/docs/get-started/install) for installation instructions.
@@ -35,19 +36,75 @@ docker pull lmsysorg/sglang:v0.5.9-rocm720-mi30x
+### Ascend A2 prerequisites (smoke tested)
diff -- docs/src/snippets/autoregressive/minimax-m25-deployment.jsx
@@ -1,5 +1,10 @@
+  const isAscend = (values) => values.hardware === 'a2' || values.hardware === 'a3';
+  const parserItems = (values) => [
+    { id: 'disabled', label: 'Disabled', default: true, disabled: isAscend(values) },
+    { id: 'enabled', label: 'Enabled', default: false, disabled: isAscend(values) }
+  ];
@@ -12,13 +17,22 @@ export const MiniMaxM25Deployment = () => {
diff -- docs/scripts/tests/minimax-m25-deployment.test.mjs
@@ -0,0 +1,156 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/MiniMax/MiniMax-M2.5.mdx` modified +473/-5; `docs/src/snippets/autoregressive/minimax-m25-deployment.jsx` modified +336/-101
  - tests: `docs/scripts/tests/minimax-m25-deployment.test.mjs` added +156/-0
- 验证与风险: 选中的变更文件包含测试 `docs/scripts/tests/minimax-m25-deployment.test.mjs`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #34241 - [Fix] [AMD] test: Recalibrate MiniMax-M2.7 GSM8K threshold 0.93->0.91 for MI300 runners

- 链接: https://github.com/sgl-project/sglang/pull/34241
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py`；关联提交 `1c967f5043e2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-1，可读 patch 10 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py` modified +2/-1 (3 lines); hunks: -64,7 +64,8 @@ def get_display_name(self) -> str:; symbols: get_display_name，涉及 `get_display_name`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py` modified +2/-1 (3 lines); hunks: -64,7 +64,8 @@ def get_display_name(self) -> str:; symbols: get_display_name
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py
@@ -64,7 +64,8 @@ def get_display_name(self) -> str:
-        accuracy_threshold=0.93,
+        # MI300: mean 0.9216 over 10x full GSM8K (exact CI config); 0.93 never passes.
+        accuracy_threshold=0.91,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/accuracy/mi30x/test_minimax_m27_eval_amd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45924 - [Doc] Cookbook: add MiniMax-M3.1

- 链接: https://github.com/sgl-project/sglang/pull/45924
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `f36ee5de93e9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1196/-2，可读 patch 1235 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` added +727/-0 (727 lines); hunks: -0,0 +1,727；`docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` added +460/-0 (460 lines); hunks: -0,0 +1,460；`docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` added +727/-0 (727 lines); hunks: -0,0 +1,727
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` added +460/-0 (460 lines); hunks: -0,0 +1,460
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx
@@ -0,0 +1,727 @@
+// MiniMax-M3.1 cookbook config. Consumed by _deployment.jsx + _playground.jsx;
+// see _deployment.jsx header for the field contract.
+export const config = (() => {
+// Shown under every Blackwell command; details in the Configuration Tips section.
+const BLACKWELL_NOTE =
+  "First launch JIT-compiles the MSA kernels (needs `FMHA_SM100_ALLOW_JIT=1`) and expects CUDA toolkit >= 13.4; "
diff -- docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx
@@ -0,0 +1,460 @@
+---
+title: MiniMax-M3.1
+description: "Deploy MiniMax-M3.1-Flash with SGLang — the static-NVFP4 build of MiniMax's sparse-attention Mixture-of-Experts reasoning model, with its bundled DSpark draft or Rad
+tag: NEW
+---
+## Deployment
diff -- docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx
@@ -1,7 +1,6 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` added +727/-0; `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` added +460/-0; `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45179 - [Perf] diffusion/minimax-h3: Batch the video VAE decoder tiles and fuse the output chain

- 链接: https://github.com/sgl-project/sglang/pull/45179
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/test/kernels/minimax_h3_vae.py`；关联提交 `0498ab7b6ee2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+1807/-121，可读 patch 2323 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/test/kernels/minimax_h3_vae.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: _h3_tiny_vae, _h3_install_gate，涉及 `_h3_tiny_vae, _h3_install_gate`。
- 代码 diff 细节:
  - `python/sglang/test/kernels/minimax_h3_vae.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: _h3_tiny_vae, _h3_install_gate
- 关键代码摘录:

```diff
diff -- python/sglang/test/kernels/minimax_h3_vae.py
@@ -0,0 +1,77 @@
+# SPDX-License-Identifier: Apache-2.0
+"""Shared MiniMax-H3 VAE fixtures for CPU and CUDA integration tests."""
+from unittest.mock import patch
+import torch
+from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
+    VaeFastPathGate,
```

- 提取文件（未人工审阅）:
  - tests: `python/sglang/test/kernels/minimax_h3_vae.py` added +77/-0
- 验证与风险: 选中的变更文件包含测试 `python/sglang/test/kernels/minimax_h3_vae.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46133 - [Fix] minimax-m3: Type nested tool-call arguments and count self-opened reasoning

- 链接: https://github.com/sgl-project/sglang/pull/46133
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/minimax_m3.py`, `test/registered/unit/function_call/test_minimax_m3_detector.py`；关联提交 `d0f517168dff`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 19 个文件，+991/-39，可读 patch 1450 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_minimax_m3_detector.py` modified +312/-0 (312 lines); hunks: -2,6 +2,7; -582,5 +583,316 @@ def test_detect_and_parse(self):; symbols: test_detect_and_parse, TestMinimaxM3SchemaLessContainers, setUp, _fetch，涉及 `test_detect_and_parse, TestMinimaxM3SchemaLessContainers, setUp`；`python/sglang/srt/function_call/minimax_m3.py` modified +84/-8 (92 lines); hunks: -24,6 +24,7; -84,6 +85,10 @@ def detect_and_parse(self, text: str, tools: List[Tool]) -> S...; symbols: MinimaxM3Detector, detect_and_parse, parses_without_tools, supports_structural_tag，涉及 `MinimaxM3Detector, detect_and_parse, parses_without_tools`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_minimax_m3_detector.py` modified +312/-0 (312 lines); hunks: -2,6 +2,7; -582,5 +583,316 @@ def test_detect_and_parse(self):; symbols: test_detect_and_parse, TestMinimaxM3SchemaLessContainers, setUp, _fetch
  - `python/sglang/srt/function_call/minimax_m3.py` modified +84/-8 (92 lines); hunks: -24,6 +24,7; -84,6 +85,10 @@ def detect_and_parse(self, text: str, tools: List[Tool]) -> S...; symbols: MinimaxM3Detector, detect_and_parse, parses_without_tools, supports_structural_tag
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_minimax_m3_detector.py
@@ -2,6 +2,7 @@
+from sglang.srt.function_call.function_call_parser import FunctionCallParser
@@ -582,5 +583,316 @@ def test_detect_and_parse(self):
+class TestMinimaxM3SchemaLessContainers(CustomTestCase):
+    """Members of a bare {"type": "object"} have no schema to type them by."""
+    def setUp(self):
+        self.tools = [
diff -- python/sglang/srt/function_call/minimax_m3.py
@@ -24,6 +24,7 @@
+UNTYPED_LITERALS = {"true": True, "false": False, "null": None}
@@ -84,6 +85,10 @@ def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult
+    @classmethod
+    def parses_without_tools(cls) -> bool:
+        return True
@@ -136,7 +141,18 @@ def _parse_block(self, block: str, tools: List[Tool]) -> List[ToolCallItem]:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_minimax_m3_detector.py` modified +312/-0
  - runtime: `python/sglang/srt/function_call/minimax_m3.py` modified +84/-8
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_minimax_m3_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46135 - [Perf] minimax-sparse: Speed up MiniMax-M3 sparse attention on Hopper

- 链接: https://github.com/sgl-project/sglang/pull/46135
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minimax/fused_store_kv_index.cuh`, `python/sglang/kernels/ops/attention/minimax_sparse/common/tile_ptr.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py` 等 7 个文件；关联提交 `db7b66c1b6a7`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 8 个文件，+685/-281，可读 patch 1342 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +265/-74 (339 lines); hunks: -7,8 +7,10; -151,24 +153,31 @@ def _decode_score_kernel(; symbols: _decode_score_kernel, _decode_score_paged_kernel, _decode_score_attn_kernel，涉及 `_decode_score_kernel, _decode_score_paged_kernel, _decode_score_attn_kernel`；`python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +164/-109 (273 lines); hunks: -6,6 +6,9; -13,29 +16,20; symbols: _gqa_share_sparse_decode_kernel, _gqa_share_sparse_decode_kernel_impl，涉及 `_gqa_share_sparse_decode_kernel, _gqa_share_sparse_decode_kernel_impl`；`python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py` modified +58/-33 (91 lines); hunks: -8,6 +8,7; -151,24 +152,31 @@ def _flash_attn_fwd_with_block_score_kernel(; symbols: _flash_attn_fwd_with_block_score_kernel, _index_block_score_only_kernel，涉及 `_flash_attn_fwd_with_block_score_kernel, _index_block_score_only_kernel`；`python/sglang/kernels/ops/attention/minimax_sparse/common/tile_ptr.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: tile_ptrs_1d, tile_ptrs_2d, tile_ptrs_3d，涉及 `tile_ptrs_1d, tile_ptrs_2d, tile_ptrs_3d`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +265/-74 (339 lines); hunks: -7,8 +7,10; -151,24 +153,31 @@ def _decode_score_kernel(; symbols: _decode_score_kernel, _decode_score_paged_kernel, _decode_score_attn_kernel
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +164/-109 (273 lines); hunks: -6,6 +6,9; -13,29 +16,20; symbols: _gqa_share_sparse_decode_kernel, _gqa_share_sparse_decode_kernel_impl
  - `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py` modified +58/-33 (91 lines); hunks: -8,6 +8,7; -151,24 +152,31 @@ def _flash_attn_fwd_with_block_score_kernel(; symbols: _flash_attn_fwd_with_block_score_kernel, _index_block_score_only_kernel
  - `python/sglang/kernels/ops/attention/minimax_sparse/common/tile_ptr.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: tile_ptrs_1d, tile_ptrs_2d, tile_ptrs_3d
  - `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py` modified +38/-26 (64 lines); hunks: -8,6 +8,7; -156,17 +157,18 @@ def _gqa_share_sparse_fwd_kernel(; symbols: _gqa_share_sparse_fwd_kernel
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py
@@ -7,8 +7,10 @@
+from sglang.srt.runtime_context import get_platform
+from ..common.tile_ptr import tile_ptrs_1d, tile_ptrs_2d
@@ -151,24 +153,31 @@ def _decode_score_kernel(
-    q_ptrs = tl.make_block_ptr(
-        base=q_ptr + pid_b * stride_q_b + pid_h * stride_q_h,
-        shape=(gqa_group_size, head_dim),
diff -- python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py
@@ -6,6 +6,9 @@
+from sglang.srt.runtime_context import get_platform
+from ..common.tile_ptr import tile_ptrs_1d, tile_ptrs_2d
@@ -13,29 +16,20 @@
+_SPARSE_DECODE_HEURISTICS = {
+    "BLOCK_SIZE_H": lambda args: max(
+        16, triton.next_power_of_2(args["gqa_group_size"])
diff -- python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py
@@ -8,6 +8,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +265/-74; `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +164/-109; `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py` modified +58/-33; `python/sglang/kernels/ops/attention/minimax_sparse/common/tile_ptr.py` added +81/-0; `python/sglang/kernels/ops/attention/minimax_sparse/prefill/topk_sparse.py` modified +38/-26; `python/sglang/kernels/jit/csrc/minimax/fused_store_kv_index.cuh` modified +38/-14
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/flash_with_topk_idx.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46140 - [Feat] quantization: Add the MiniMax-M3.1 NVFP4 MoE method

- 链接: https://github.com/sgl-project/sglang/pull/46140
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/minimax_vl.py`, `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py`, `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py`；关联提交 `a99c7d050fae`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 15 个文件，+773/-15，可读 patch 1008 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py` added +380/-0 (380 lines); hunks: -0,0 +1,380; symbols: MiniMaxM3Nvfp4Config, __init__, get_min_capability, get_name，涉及 `MiniMaxM3Nvfp4Config, __init__, get_min_capability`；`python/sglang/srt/configs/minimax_vl.py` modified +51/-0 (51 lines); hunks: -1,5 +1,6; -58,3 +59,53 @@ def __init__(; symbols: __init__, MiniMaxM3VLConfig, configure_minimax_m3_dspark，涉及 `__init__, MiniMaxM3VLConfig, configure_minimax_m3_dspark`；`test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py` added +236/-0 (236 lines); hunks: -0,0 +1,236; symbols: _quantize, _fake_quant_per_token, _swigluoai, _build_layer，涉及 `_quantize, _fake_quant_per_token, _swigluoai`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py` added +380/-0 (380 lines); hunks: -0,0 +1,380; symbols: MiniMaxM3Nvfp4Config, __init__, get_min_capability, get_name
  - `python/sglang/srt/configs/minimax_vl.py` modified +51/-0 (51 lines); hunks: -1,5 +1,6; -58,3 +59,53 @@ def __init__(; symbols: __init__, MiniMaxM3VLConfig, configure_minimax_m3_dspark
  - `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py` added +236/-0 (236 lines); hunks: -0,0 +1,236; symbols: _quantize, _fake_quant_per_token, _swigluoai, _build_layer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py
@@ -0,0 +1,380 @@
+# SPDX-License-Identifier: Apache-2.0
+from __future__ import annotations
+import logging
+from typing import Any
+import torch
+from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
diff -- python/sglang/srt/configs/minimax_vl.py
@@ -1,5 +1,6 @@
+import copy
@@ -58,3 +59,53 @@ def __init__(
+def configure_minimax_m3_dspark(config):
+    """Translate an M3.1 DSpark draft checkpoint to the public draft config contract."""
+    text = copy.deepcopy(getattr(config, "text_config", config))
+    if isinstance(text, dict):
diff -- test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py
@@ -0,0 +1,236 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py` added +380/-0; `python/sglang/srt/configs/minimax_vl.py` modified +51/-0
  - tests: `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py` added +236/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46506 - [Doc] cookbook: Add MiniMax-M3.1-Flash AgentX launches and refresh with nine InferenceX PRs

- 链接: https://github.com/sgl-project/sglang/pull/46506
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`, `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `3f29ad11451c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+4026/-887，可读 patch 6689 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` added +2599/-0 (2599 lines); hunks: -0,0 +1,2599；`docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +14/-1 (15 lines); hunks: -70,7 +70,7 @@ Pick your hardware + recipe to generate the launch command. Th...; -80,6 +80,19 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` added +2599/-0 (2599 lines); hunks: -0,0 +1,2599
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +14/-1 (15 lines); hunks: -70,7 +70,7 @@ Pick your hardware + recipe to generate the launch command. Th...; -80,6 +80,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx
@@ -0,0 +1,2599 @@
+// GENERATED by the sa-infx-cookbook sync scripts — do not edit by hand.
+// Launch commands mirrored from SemiAnalysis InferenceX AgentX submissions
+// (SemiAnalysisAI/InferenceX main@1c3e892a8493 plus open PRs #4333, #4346, #4417, #4434, #4455, #4490, #4491, #4492, #4524), with SA-specific settings removed.
+export const agentx = {
+ "model": "MiniMax-M3.1-Flash",
+ "generatedOn": "2026-10-25",
diff -- docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx
@@ -70,7 +70,7 @@ Pick your hardware + recipe to generate the launch command. The serving strategi
-<Deployment config={config} />
+<Deployment config={config} agenticLink="agentic-long-context-deployment" />
@@ -80,6 +80,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
+## Agentic Long-Context Deployment
+Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends
+- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind `sglang_rou
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` added +2599/-0; `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +14/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46546 - [Doc] cookbook: MiniMax-M3.1 GB200 recipes and B200 Low-Latency (MonoKernel)

- 链接: https://github.com/sgl-project/sglang/pull/46546
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`, `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `e1c4b273afd9`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+131/-12，可读 patch 235 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` modified +128/-9 (137 lines); hunks: -24,14 +24,15 @@ const DFLASH2_FLAGS = [; -43,7 +44,7 @@ const MONOKERNEL_NOTE =；`docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +3/-3 (6 lines); hunks: -63,7 +63,7 @@ For how to launch the image, see [Install → Method 3: Using Do...; -118,7 +118,7 @@ import { agentx } from "/src/snippets/agentx/MiniMaxAI/minim...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` modified +128/-9 (137 lines); hunks: -24,14 +24,15 @@ const DFLASH2_FLAGS = [; -43,7 +44,7 @@ const MONOKERNEL_NOTE =
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +3/-3 (6 lines); hunks: -63,7 +63,7 @@ For how to launch the image, see [Install → Method 3: Using Do...; -118,7 +118,7 @@ import { agentx } from "/src/snippets/agentx/MiniMaxAI/minim...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx
@@ -24,14 +24,15 @@ const DFLASH2_FLAGS = [
-const BLACKWELL_HW = ["b300", "gb300", "b200"];
+const BLACKWELL_HW = ["b300", "gb300", "b200", "gb200"];
-// The plugin declares sm_100 and sm_103 at TP4 only;
-// only B300 has been measured, so GB300 / B200 get no cell yet.
+// The plugin declares sm_100 and sm_103 at TP4 only. B300 is measured; the GB300,
+// B200 and GB200 cells run the same command (final verification of B200 and GB200
diff -- docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx
@@ -63,7 +63,7 @@ For how to launch the image, see [Install → Method 3: Using Docker](../../../d
-- **Low-Latency** — fastest responses with a few users at once. On B300 it serves one request at a time through the MSA-V1 MonoKernel; on AMD it is a TP4 recipe for up to about 32
+- **Low-Latency** — fastest responses with a few users at once. On B300, GB300, B200 and GB200 it serves one request at a time through the MSA-V1 MonoKernel; on AMD it is a TP4 re
@@ -118,7 +118,7 @@ import { agentx } from "/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx";
-The B300 **Low-Latency** recipe serves batch-size-1 decode through the MSA-V1 MonoKernel plugin with `--monokernel-backend msa`. The plugin supports Blackwell sm_100 and sm_103 (B
+The B300 **Low-Latency** recipe serves batch-size-1 decode through the MSA-V1 MonoKernel plugin with `--monokernel-backend msa`. The plugin supports Blackwell sm_100 and sm_103 (B
@@ -129,7 +129,7 @@ The B300 **Low-Latency** recipe serves batch-size-1 decode through the MSA-V1 Mo
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` modified +128/-9; `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +3/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46547 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches with MiniMax-M3.1-Flash B200 / GB200 HiCache points

- 链接: https://github.com/sgl-project/sglang/pull/46547
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `d42e1ee7e10a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+273/-147，可读 patch 743 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +197/-40 (237 lines); hunks: -1,31 +1,26; -34,9 +29,9 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +197/-40 (237 lines); hunks: -1,31 +1,26; -34,9 +29,9 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx
@@ -1,31 +1,26 @@
-// (SemiAnalysisAI/InferenceX main@1c3e892a8493 plus open PRs #4333, #4346, #4417, #4434, #4455, #4490, #4491, #4492, #4524), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@65a6dd197872 plus open PRs #4333, #4346, #4417, #4434, #4455, #4490, #4491, #4524), with SA-specific settings removed.
- "generatedOn": "2026-10-25",
+ "generatedOn": "2026-10-26",
-  "main": "1c3e892a8493ae4bc6b25bc688ccd6d6916742c3",
+  "main": "65a6dd1978720f65099fea8c4d5ac5eddfdfd8d7",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +197/-40
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45925 - [Feat] minimax: Support MiniMax-M3.1-Flash

- 链接: https://github.com/sgl-project/sglang/pull/45925
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py`, `python/sglang/srt/disaggregation/minimax.py`, `python/sglang/srt/mem_cache/pool_host/minimax_m3_nvfp4.py`, `python/sglang/srt/models/dspark_minimax.py`, `python/sglang/srt/models/minimax_m3.py` 等 14 个文件；关联提交 `a9bf8c76a011`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 63 个文件，+6257/-324，可读 patch 8046 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/minimax_m3_vl.py` modified +637/-101 (738 lines); hunks: -2,68 +2,160; -119,6 +211,31 @@ async def get_video_tensor(; symbols: _compute_aligned_size, get_hw_multiple_of, _check_max_long_side_pixel, _check_video_fps，涉及 `_compute_aligned_size, get_hw_multiple_of, _check_max_long_side_pixel`；`test/registered/unit/multimodal/test_minimax_m31_processor.py` added +557/-0 (557 lines); hunks: -0,0 +1,557; symbols: _image, FakeDecoder, __init__, __len__，涉及 `_image, FakeDecoder, __init__`；`test/registered/unit/models/test_minimax_m31_model.py` added +484/-0 (484 lines); hunks: -0,0 +1,484; symbols: draft_config, server_args, packed_moe_hf, TestMiniMaxM31ConfigResolution，涉及 `draft_config, server_args, packed_moe_hf`；`python/sglang/srt/models/dspark_minimax.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: DSparkMiniMaxAttention, __init__, kv_proj_only, apply_k_norm，涉及 `DSparkMiniMaxAttention, __init__, kv_proj_only`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/minimax_m3_vl.py` modified +637/-101 (738 lines); hunks: -2,68 +2,160; -119,6 +211,31 @@ async def get_video_tensor(; symbols: _compute_aligned_size, get_hw_multiple_of, _check_max_long_side_pixel, _check_video_fps
  - `test/registered/unit/multimodal/test_minimax_m31_processor.py` added +557/-0 (557 lines); hunks: -0,0 +1,557; symbols: _image, FakeDecoder, __init__, __len__
  - `test/registered/unit/models/test_minimax_m31_model.py` added +484/-0 (484 lines); hunks: -0,0 +1,484; symbols: draft_config, server_args, packed_moe_hf, TestMiniMaxM31ConfigResolution
  - `python/sglang/srt/models/dspark_minimax.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: DSparkMiniMaxAttention, __init__, kv_proj_only, apply_k_norm
  - `python/sglang/srt/models/minimax_m3.py` modified +278/-26 (304 lines); hunks: -33,9 +33,11; -50,6 +52,7; symbols: __init__, ebias_weight_loader
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/minimax_m3_vl.py
@@ -2,68 +2,160 @@
+import itertools
-import re
-from typing import Dict, List, Optional, Tuple, Union
+from functools import cached_property
+from typing import Any, Dict, List, Optional, Tuple
+import torchvision.transforms.v2.functional as tvF
diff -- test/registered/unit/multimodal/test_minimax_m31_processor.py
@@ -0,0 +1,557 @@
+"""M3.1 media resize, per-request limits, and token expansion."""
+import asyncio
+import unittest
+from types import SimpleNamespace
+from unittest.mock import AsyncMock, Mock, patch
+import numpy as np
diff -- test/registered/unit/models/test_minimax_m31_model.py
@@ -0,0 +1,484 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/minimax_m3_vl.py` modified +637/-101; `python/sglang/srt/models/dspark_minimax.py` added +326/-0; `python/sglang/srt/models/minimax_m3.py` modified +278/-26; `python/sglang/srt/multimodal/processors/minimax_m31_media.py` added +82/-0; `python/sglang/srt/models/minimax_vl_common.py` modified +44/-13; `python/sglang/srt/models/minimax_m3_vl.py` modified +52/-2
  - tests: `test/registered/unit/multimodal/test_minimax_m31_processor.py` added +557/-0; `test/registered/unit/models/test_minimax_m31_model.py` added +484/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/multimodal/test_minimax_m31_processor.py`, `test/registered/unit/models/test_minimax_m31_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46868 - [Feat] minimax-m3.1: Support DSpark on Hopper

- 链接: https://github.com/sgl-project/sglang/pull/46868
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py`, `test/registered/amd/test_minimax_rocm_verify.py`, `test/registered/unit/models/test_minimax_m31_model.py`；关联提交 `b142fcde837e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 6 个文件，+44/-14，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_minimax_m31_model.py` modified +18/-2 (20 lines)；`python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` modified +12/-3 (15 lines)；`test/registered/amd/test_minimax_rocm_verify.py` modified +2/-2 (4 lines)。
- 代码 diff 细节:
  - `test/registered/unit/models/test_minimax_m31_model.py` modified +18/-2 (20 lines)
  - `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` modified +12/-3 (15 lines)
  - `test/registered/amd/test_minimax_rocm_verify.py` modified +2/-2 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_minimax_m31_model.py` modified +18/-2; `test/registered/amd/test_minimax_rocm_verify.py` modified +2/-2
  - runtime: `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` modified +12/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_minimax_m31_model.py`, `test/registered/amd/test_minimax_rocm_verify.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47303 - [Doc] cookbook: Add MiniMax-M3.1-Flash B300 TP2 SPF AgentX points

- 链接: https://github.com/sgl-project/sglang/pull/47303
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `d21312495642`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+331/-4，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +331/-4 (335 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +331/-4 (335 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +331/-4
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46627 - [Test] minimax-m3.1: Add nightly e2e tests on H200 and B300

- 链接: https://github.com/sgl-project/sglang/pull/46627
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models_large/test_minimax_m31_flash_gb300.py`, `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py`；关联提交 `0d01c3c12976`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+219/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models_large/test_minimax_m31_flash_gb300.py` added +126/-0 (126 lines)；`test/registered/e2e/models_large/test_minimax_m31_flash_h200.py` added +52/-0 (52 lines)。
- 代码 diff 细节:
  - `test/registered/e2e/models_large/test_minimax_m31_flash_gb300.py` added +126/-0 (126 lines)
  - `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py` added +52/-0 (52 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models_large/test_minimax_m31_flash_gb300.py` added +126/-0; `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py` added +52/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models_large/test_minimax_m31_flash_gb300.py`, `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45174 - [Fix] Minimax-M3: Deterministic tie-breaking in the CUDA radix decode top-k

- 链接: https://github.com/sgl-project/sglang/pull/45174
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh`, `test/registered/kernels/ops/attention/test_minimax_decode_topk.py`；关联提交 `006ad251695d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+69/-11，可读 patch 137 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +46/-11 (57 lines); hunks: -62,7 +62,6 @@ struct TopKTraitImpl {; -372,6 +371,20 @@ struct TopKTraitImpl {；`test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +23/-0 (23 lines); hunks: -118,6 +118,29 @@ def test_decode_topk_adversarial(kind):; symbols: test_decode_topk_adversarial, test_decode_topk_ties_pick_lowest_ids, test_decode_topk_small_num_blocks，涉及 `test_decode_topk_adversarial, test_decode_topk_ties_pick_lowest_ids, test_decode_topk_small_num_blocks`。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +46/-11 (57 lines); hunks: -62,7 +62,6 @@ struct TopKTraitImpl {; -372,6 +371,20 @@ struct TopKTraitImpl {
  - `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +23/-0 (23 lines); hunks: -118,6 +118,29 @@ def test_decode_topk_adversarial(kind):; symbols: test_decode_topk_adversarial, test_decode_topk_ties_pick_lowest_ids, test_decode_topk_small_num_blocks
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh
@@ -62,7 +62,6 @@ struct TopKTraitImpl {
-    alignas(128) uint32_t counter_final;
@@ -372,6 +371,20 @@ struct TopKTraitImpl {
+    // Number of threads with a lower tx whose `flag` is set; called by the whole
+    // CTA. Final-round ties are exactly equal scores; ranking them by block id
+    // makes the selection deterministic (lower id wins, as in the small path).
+    const auto block_rank = [&](bool flag) -> uint32_t {
diff -- test/registered/kernels/ops/attention/test_minimax_decode_topk.py
@@ -118,6 +118,29 @@ def test_decode_topk_adversarial(kind):
+@pytest.mark.parametrize("nb", [300, 512, 2000, 3000, 9000])
+@pytest.mark.parametrize("levels", [2, 4, 1])
+def test_decode_topk_ties_pick_lowest_ids(nb, levels):
+    """Exactly equal scores are broken by block id (lower id wins), the same rule as
+    the small-row path, so repeated calls select the same blocks: one-element-per-
+    thread rows (nb <= 512) and register-bucket rows (nb > 512)."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +46/-11
  - tests: `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +23/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_minimax_decode_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47623 - [Doc] cookbook: Update MiniMax-M3.1-Flash AgentX launches

- 链接: https://github.com/sgl-project/sglang/pull/47623
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `7adb930d630f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+901/-1，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +901/-1 (902 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +901/-1 (902 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +901/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47699 - [Doc] cookbook: Add MiniMax-M3.1-Flash GB300 PD AgentX points

- 链接: https://github.com/sgl-project/sglang/pull/47699
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `592754fc5eb5`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+748/-1，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +748/-1 (749 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +748/-1 (749 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +748/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47789 - [CI] nightly: Disable the MiniMax-M3.1-Flash H200 test while it times out

- 链接: https://github.com/sgl-project/sglang/pull/47789
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py`；关联提交 `cdc2f7d1b21d`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+6/-1，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py` modified +6/-1 (7 lines)。
- 代码 diff 细节:
  - `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py` modified +6/-1 (7 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py` modified +6/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models_large/test_minimax_m31_flash_h200.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46690 - [Feat] [AMD] minimax: gfx950 sparse attention, NVFP4 KV and DSpark verify kernels

- 链接: https://github.com/sgl-project/sglang/pull/46690
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py`, `python/sglang/kernels/ops/attention/minimax_sparse/common/nvfp4.py`, `python/sglang/kernels/ops/attention/minimax_sparse/common/nvfp4_gfx950.py`, `python/sglang/kernels/ops/attention/minimax_sparse/common/out_quant_gfx950.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` 等 19 个文件；关联提交 `03f90543787c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 25 个文件，+6495/-225，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +2/-0 (2 lines)；`python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` modified +829/-29 (858 lines)；`python/sglang/kernels/ops/attention/minimax_sparse/decode/nvfp4_decode_gfx950.py` added +803/-0 (803 lines)；`python/sglang/kernels/ops/attention/minimax_sparse/decode/verify_topk_gfx950.py` added +715/-0 (715 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +2/-0 (2 lines)
  - `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` modified +829/-29 (858 lines)
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/nvfp4_decode_gfx950.py` added +803/-0 (803 lines)
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/verify_topk_gfx950.py` added +715/-0 (715 lines)
  - `python/sglang/kernels/ops/attention/minimax_sparse/prefill/index_topk_gfx950.py` added +632/-0 (632 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +2/-0; `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` modified +829/-29; `python/sglang/kernels/ops/attention/minimax_sparse/decode/nvfp4_decode_gfx950.py` added +803/-0; `python/sglang/kernels/ops/attention/minimax_sparse/decode/verify_topk_gfx950.py` added +715/-0; `python/sglang/kernels/ops/attention/minimax_sparse/prefill/index_topk_gfx950.py` added +632/-0; `python/sglang/kernels/ops/attention/minimax_sparse/decode/verify_topk_idx.py` added +492/-0
  - tests: `test/registered/kernels/ops/attention/test_minimax_gfx950_prefill.py` added +526/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_minimax_gfx950_prefill.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46691 - [Feat] [AMD] minimax: gfx950 MoE, router GEMV, block-fp8 GEMM and fp8 producer kernels

- 链接: https://github.com/sgl-project/sglang/pull/46691
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py`, `test/registered/kernels/ops/layernorm/test_minimax_m3_rmsnorm.py`；关联提交 `e37c1fb020ac`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 23 个文件，+3843/-65，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py` modified +250/-0 (250 lines)；`test/registered/kernels/ops/layernorm/test_minimax_m3_rmsnorm.py` modified +144/-1 (145 lines)。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py` modified +250/-0 (250 lines)
  - `test/registered/kernels/ops/layernorm/test_minimax_m3_rmsnorm.py` modified +144/-1 (145 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py` modified +250/-0
  - tests: `test/registered/kernels/ops/layernorm/test_minimax_m3_rmsnorm.py` modified +144/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/layernorm/test_minimax_m3_rmsnorm.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47791 - [Doc] cookbook: Sync MiniMax-M3.1-Flash GB300 AgentX points

- 链接: https://github.com/sgl-project/sglang/pull/47791
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `2b38f4a6edc4`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+831/-463，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +831/-463 (1294 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +831/-463 (1294 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +831/-463
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47675 - [Refactor] memory-pool: Build MiniMax K-only index host pools from buffer info

- 链接: https://github.com/sgl-project/sglang/pull/47675
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py`；关联提交 `a7c9c3cad0e6`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 9 个文件，+336/-97，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py` modified +133/-62 (195 lines)；`python/sglang/srt/mem_cache/pool_host/mha.py` modified +46/-28 (74 lines)；`python/sglang/srt/mem_cache/memory_pool.py` modified +30/-0 (30 lines)；`python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +8/-4 (12 lines)。
- 代码 diff 细节:
  - `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py` modified +133/-62 (195 lines)
  - `python/sglang/srt/mem_cache/pool_host/mha.py` modified +46/-28 (74 lines)
  - `python/sglang/srt/mem_cache/memory_pool.py` modified +30/-0 (30 lines)
  - `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +8/-4 (12 lines)
  - `python/sglang/srt/hardware_backend/npu/memory_pool_npu.py` modified +3/-0 (3 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py` modified +133/-62
  - runtime: `python/sglang/srt/mem_cache/pool_host/mha.py` modified +46/-28; `python/sglang/srt/mem_cache/memory_pool.py` modified +30/-0; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +8/-4; `python/sglang/srt/hardware_backend/npu/memory_pool_npu.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/mem_cache/test_minimax_sparse_pool_host_unit.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47844 - [Doc] [AMD] cookbook: Verify MiniMax-M3.1-Flash High-Throughput on MI355X

- 链接: https://github.com/sgl-project/sglang/pull/47844
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`, `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `3e884832882a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+8/-4，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` modified +7/-3 (10 lines)；`docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +1/-1 (2 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` modified +7/-3 (10 lines)
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +1/-1 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` modified +7/-3; `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48070 - [Doc] cookbook: Add MiniMax-M3.1-Flash GB300 MonoKernel and DEP16 AgentX points

- 链接: https://github.com/sgl-project/sglang/pull/48070
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `c68083d53c54`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+127/-14，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +127/-14 (141 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +127/-14 (141 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +127/-14
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47119 - [Feat] sgl-router: Render MiniMax-M3 and M3.1 through sglang-processor

- 链接: https://github.com/sgl-project/sglang/pull/47119
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/sglang-processor/src/render/models/minimax_m3.rs`, `rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json`, `rust/sglang-processor/tests/fixtures/parity/minimax-m3.json`；关联提交 `4387a94cf218`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 57 个文件，+2376/-157，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/sglang-processor/src/render/models/minimax_m3.rs` added +645/-0 (645 lines)；`rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json` added +242/-0 (242 lines)；`rust/sglang-processor/tests/fixtures/parity/minimax-m3.json` added +242/-0 (242 lines)。
- 代码 diff 细节:
  - `rust/sglang-processor/src/render/models/minimax_m3.rs` added +645/-0 (645 lines)
  - `rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json` added +242/-0 (242 lines)
  - `rust/sglang-processor/tests/fixtures/parity/minimax-m3.json` added +242/-0 (242 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `rust/sglang-processor/src/render/models/minimax_m3.rs` added +645/-0
  - tests: `rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json` added +242/-0; `rust/sglang-processor/tests/fixtures/parity/minimax-m3.json` added +242/-0
- 验证与风险: 选中的变更文件包含测试 `rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json`, `rust/sglang-processor/tests/fixtures/parity/minimax-m3.json`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48125 - [Feat] unified_cache: Support MiniMax-M3.1 in the direct external linker

- 链接: https://github.com/sgl-project/sglang/pull/48125
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py`；关联提交 `1ea5f8c6f7f9`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+139/-3，可读 patch 170 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/mem_cache/test_linker_pool_assembler.py` modified +68/-0 (68 lines); hunks: -917,6 +917,74 @@ def resolve(dcp_size=1):; symbols: resolve, test_minimax_m31_nvfp4_maps_page_rows_and_draft, page_rows, test_unsupported_strategy_fails_with_context，涉及 `resolve, test_minimax_m31_nvfp4_maps_page_rows_and_draft, page_rows`；`python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py` modified +64/-3 (67 lines); hunks: -556,6 +556,14 @@ def _build_mamba_device_pool_group(; -570,9 +578,62 @@ def _build_mamba_device_pool_group(; symbols: _build_mamba_device_pool_group, _sidecar_draft_entries, _build_minimax_m3_nvfp4_device_pool_group, resolve_hybrid_device_pool_group，涉及 `_build_mamba_device_pool_group, _sidecar_draft_entries, _build_minimax_m3_nvfp4_device_pool_group`。
- 代码 diff 细节:
  - `test/registered/unit/mem_cache/test_linker_pool_assembler.py` modified +68/-0 (68 lines); hunks: -917,6 +917,74 @@ def resolve(dcp_size=1):; symbols: resolve, test_minimax_m31_nvfp4_maps_page_rows_and_draft, page_rows, test_unsupported_strategy_fails_with_context
  - `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py` modified +64/-3 (67 lines); hunks: -556,6 +556,14 @@ def _build_mamba_device_pool_group(; -570,9 +578,62 @@ def _build_mamba_device_pool_group(; symbols: _build_mamba_device_pool_group, _sidecar_draft_entries, _build_minimax_m3_nvfp4_device_pool_group, resolve_hybrid_device_pool_group
- 关键代码摘录:

```diff
diff -- test/registered/unit/mem_cache/test_linker_pool_assembler.py
@@ -917,6 +917,74 @@ def resolve(dcp_size=1):
+    def test_minimax_m31_nvfp4_maps_page_rows_and_draft(self):
+        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
+        from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import (
+            MiniMaxM3Nvfp4IndexKPool,
+            MiniMaxM3Nvfp4KVPool,
+            MiniMaxM3Nvfp4MainKVPool,
diff -- python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py
@@ -556,6 +556,14 @@ def _build_mamba_device_pool_group(
+    entries.extend(_sidecar_draft_entries(params, page_size))
+    num_layers = max(layer for entry in entries for layer in entry.layer_mapping)
+    # Not rank_replicated: the Mamba state is TP-sharded.
+    return DevicePoolGroup(entries, num_layers + 1, page_size)
+def _sidecar_draft_entries(params: Any, page_size: int) -> list[DevicePoolEntry]:
+    entries = []
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/mem_cache/test_linker_pool_assembler.py` modified +68/-0
  - runtime: `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py` modified +64/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/mem_cache/test_linker_pool_assembler.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47187 - [Doc] minimax-m3: Route GB300 decode to trtllm_mha in the cookbook recipe (prefill stays fa4)

- 链接: https://github.com/sgl-project/sglang/pull/47187
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `docs/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`；关联提交 `77b6e593e40f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+73/-112，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +40/-50 (90 lines)；`docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +18/-17 (35 lines)；`docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +15/-45 (60 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +40/-50 (90 lines)
  - `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +18/-17 (35 lines)
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +15/-45 (60 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx` modified +40/-50; `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +18/-17; `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +15/-45
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/MiniMaxAI/minimax-m3-benchmarks.jsx`, `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46597 - [Perf] [NVIDIA] minimax-sparse: Run the decode indexer CP on Hopper at TP4 and TP8

- 链接: https://github.com/sgl-project/sglang/pull/46597
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `test/registered/kernels/ops/attention/test_minimax_indexer_cp.py`, `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py`；关联提交 `2fd45ed82fe0`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+246/-19，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +33/-17 (50 lines)；`test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` modified +41/-0 (41 lines)；`test/registered/kernels/ops/attention/test_minimax_indexer_cp.py` added +170/-0 (170 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +33/-17 (50 lines)
  - `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` modified +41/-0 (41 lines)
  - `test/registered/kernels/ops/attention/test_minimax_indexer_cp.py` added +170/-0 (170 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +33/-17
  - tests: `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` modified +41/-0; `test/registered/kernels/ops/attention/test_minimax_indexer_cp.py` added +170/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py`, `test/registered/kernels/ops/attention/test_minimax_indexer_cp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48531 - [Perf] [NVIDIA] fp8: Let the Hopper block GEMV take K=6144 for MiniMax M3.1

- 链接: https://github.com/sgl-project/sglang/pull/48531
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py`；关联提交 `ad951803d69a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+10/-2，可读 patch 29 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py` modified +10/-2 (12 lines); hunks: -12,6 +12,10; -89,11 +93,15 @@ def use_hopper_fp8_block_gemv(; symbols: use_hopper_fp8_block_gemv，涉及 `use_hopper_fp8_block_gemv`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py` modified +10/-2 (12 lines); hunks: -12,6 +12,10; -89,11 +93,15 @@ def use_hopper_fp8_block_gemv(; symbols: use_hopper_fp8_block_gemv
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py
@@ -12,6 +12,10 @@
+# MiniMax M3.1 projections, M <= 8 only (8 x K bytes of slab). Measured against
+# DeepGEMM on H200: this K pays up to this N, N=9856 is slower.
+_WIDE_K = 6144
+_WIDE_K_MAX_N = 8192
@@ -89,11 +93,15 @@ def use_hopper_fp8_block_gemv(
-        and k % 128 == 0
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py` modified +10/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46693 - [Feat] [AMD] minimax: Support MiniMax-M3.1-Flash on MI350X / MI355X (gfx950)

- 链接: https://github.com/sgl-project/sglang/pull/46693
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py`, `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py`, `python/sglang/srt/arg_groups/model_overrides/minimax_m3_hip.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py` 等 23 个文件；关联提交 `917c27f1a444`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 56 个文件，+2305/-1504，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_common/amd/minimax_m3_hip.py` added +297/-0 (297 lines)；`test/registered/unit/models/test_minimax_m31_model.py` modified +205/-7 (212 lines)；`python/sglang/srt/layers/quantization/minimax_m3_nvfp4_hip.py` added +182/-0 (182 lines)；`python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +71/-6 (77 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_common/amd/minimax_m3_hip.py` added +297/-0 (297 lines)
  - `test/registered/unit/models/test_minimax_m31_model.py` modified +205/-7 (212 lines)
  - `python/sglang/srt/layers/quantization/minimax_m3_nvfp4_hip.py` added +182/-0 (182 lines)
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +71/-6 (77 lines)
  - `python/sglang/srt/models/minimax_common/amd/minimax_m3_hip_moe.py` added +73/-0 (73 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_common/amd/minimax_m3_hip.py` added +297/-0; `python/sglang/srt/layers/quantization/minimax_m3_nvfp4_hip.py` added +182/-0; `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +71/-6; `python/sglang/srt/models/minimax_common/amd/minimax_m3_hip_moe.py` added +73/-0; `python/sglang/srt/models/minimax_m3.py` modified +47/-7; `python/sglang/srt/models/minimax_common/minimax_weight_loader.py` added +46/-0
  - tests: `test/registered/unit/models/test_minimax_m31_model.py` modified +205/-7
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_minimax_m31_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46694 - [Perf] [AMD] minimax: decode indexer CP for DSpark verify on the NVFP4 index cache

- 链接: https://github.com/sgl-project/sglang/pull/46694
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/decode/verify_topk_gfx950.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/models/minimax_m3.py`, `python/sglang/srt/models/minimax_m3_vl.py` 等 8 个文件；关联提交 `3e38c5b77ade`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 10 个文件，+823/-78，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +85/-10 (95 lines)；`test/registered/unit/models/test_minimax_m31_model.py` modified +20/-3 (23 lines)；`python/sglang/srt/models/minimax_m3.py` modified +9/-4 (13 lines)；`python/sglang/srt/models/minimax_m3_vl.py` modified +8/-4 (12 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +85/-10 (95 lines)
  - `test/registered/unit/models/test_minimax_m31_model.py` modified +20/-3 (23 lines)
  - `python/sglang/srt/models/minimax_m3.py` modified +9/-4 (13 lines)
  - `python/sglang/srt/models/minimax_m3_vl.py` modified +8/-4 (12 lines)
  - `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` modified +10/-1 (11 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +85/-10; `python/sglang/srt/models/minimax_m3.py` modified +9/-4; `python/sglang/srt/models/minimax_m3_vl.py` modified +8/-4; `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +8/-1; `python/sglang/kernels/ops/attention/minimax_sparse/decode/verify_topk_gfx950.py` modified +468/-48
  - tests: `test/registered/unit/models/test_minimax_m31_model.py` modified +20/-3; `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` modified +10/-1; `test/registered/amd/test_minimax_indexer_cp_ipc.py` added +201/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_minimax_m31_model.py`, `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py`, `test/registered/amd/test_minimax_indexer_cp_ipc.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49088 - [Perf] [NVIDIA] minimax-sparse: Run the decode indexer CP on Hopper at TP8 with attention DP2

- 链接: https://github.com/sgl-project/sglang/pull/49088
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py`, `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py`；关联提交 `4668f37139dd`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+14/-8，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +11/-7 (18 lines)；`test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` modified +3/-1 (4 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +11/-7 (18 lines)
  - `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` modified +3/-1 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py` modified +11/-7
  - tests: `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py` modified +3/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/attention/test_minimax_indexer_cp_gate.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46052 - [Doc] cookbook: Fix the dead MiniMax-H3 "Learn more" anchors

- 链接: https://github.com/sgl-project/sglang/pull/46052
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx`；关联提交 `1be97a0a6312`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-5，可读 patch 45 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx` modified +5/-5 (10 lines); hunks: -324,7 +324,7 @@ return {; -389,7 +389,7 @@ return {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx` modified +5/-5 (10 lines); hunks: -324,7 +324,7 @@ return {; -389,7 +389,7 @@ return {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx
@@ -324,7 +324,7 @@ return {
-      learnMore: "#7-feature-contracts-and-advanced-recipes",
+      learnMore: "#9-feature-contracts-and-advanced-recipes",
@@ -389,7 +389,7 @@ return {
-      learnMore: "#7-feature-contracts-and-advanced-recipes",
+      learnMore: "#9-feature-contracts-and-advanced-recipes",
@@ -425,7 +425,7 @@ return {
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx` modified +5/-5
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46944 - [CI] [AMD] minimax-m3.1: Add a MI35x MXFP4 + DSpark nightly accuracy gate

- 链接: https://github.com/sgl-project/sglang/pull/46944
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_minimax_m31_flash_mxfp4_eval_mi35x.py`；关联提交 `fa703d685adc`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+84/-12，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/accuracy/mi35x/test_minimax_m31_flash_mxfp4_eval_mi35x.py` added +73/-0 (73 lines)。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_minimax_m31_flash_mxfp4_eval_mi35x.py` added +73/-0 (73 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/accuracy/mi35x/test_minimax_m31_flash_mxfp4_eval_mi35x.py` added +73/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/accuracy/mi35x/test_minimax_m31_flash_mxfp4_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49552 - [Feat] diffusion/model: Support MiniMaxAI/MiniMax-H3-Image

- 链接: https://github.com/sgl-project/sglang/pull/49552
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx`；关联提交 `170804b40a40`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 89 个文件，+8509/-331，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` added +364/-0 (364 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` added +364/-0 (364 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` added +364/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #49793 - [CI] [NPU] accuracy: Add 8-NPU suite for MiniMax-M2.5 W8A8 4p GPQA

- 链接: https://github.com/sgl-project/sglang/pull/49793
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/minimax_m2_5/test_npu_minimax_m2_5_w8a8_4p_in64k_out1k_prefix90_50ms_gpqa.py`；关联提交 `c4878019d3af`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+19/-1，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/minimax_m2_5/test_npu_minimax_m2_5_w8a8_4p_in64k_out1k_prefix90_50ms_gpqa.py` modified +1/-1 (2 lines)。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/minimax_m2_5/test_npu_minimax_m2_5_w8a8_4p_in64k_out1k_prefix90_50ms_gpqa.py` modified +1/-1 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/minimax_m2_5/test_npu_minimax_m2_5_w8a8_4p_in64k_out1k_prefix90_50ms_gpqa.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/minimax_m2_5/test_npu_minimax_m2_5_w8a8_4p_in64k_out1k_prefix90_50ms_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49707 - [Feat] [AMD] diffusion: Run MiniMax-H3-Image on ROCm and add MI300X/MI325X/MI350X/MI355X cookbook recipes

- 链接: https://github.com/sgl-project/sglang/pull/49707
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx`；关联提交 `0f512dbfc5a8`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 6 个文件，+240/-27，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` modified +20/-8 (28 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` modified +20/-8 (28 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` modified +20/-8
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #50489 - [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX MiniMax-M3.1-Flash DSpark curve on MI35x

- 链接: https://github.com/sgl-project/sglang/pull/50489
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/perf/mi35x/test_minimax_m31_flash_agentx_mi35x.py`；关联提交 `ddc8a02a384e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+157/-2，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/perf/mi35x/test_minimax_m31_flash_agentx_mi35x.py` added +44/-0 (44 lines)。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_minimax_m31_flash_agentx_mi35x.py` added +44/-0 (44 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/perf/mi35x/test_minimax_m31_flash_agentx_mi35x.py` added +44/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/perf/mi35x/test_minimax_m31_flash_agentx_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51382 - [Perf] MiniMax-M3: overlap the shared expert with MegaMoE under CUDA graph

- 链接: https://github.com/sgl-project/sglang/pull/51382
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`；关联提交 `0ab0e9d5d0d7`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+25/-2，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_m3.py` modified +25/-2 (27 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +25/-2 (27 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +25/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36691 - [Fix] function_call: Make MiniMax-M2 streaming match detect_and_parse

- 链接: https://github.com/sgl-project/sglang/pull/36691
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/minimax_m2.py`, `test/registered/unit/function_call/test_minimax_m2_detector.py`；关联提交 `752473e61b00`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+140/-28，可读 patch 194 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_minimax_m2_detector.py` added +99/-0 (99 lines); hunks: -0,0 +1,99; symbols: TestMinimaxM2DetectorStreaming, setUp, _stream, assert_stream_matches_final，涉及 `TestMinimaxM2DetectorStreaming, setUp, _stream`；`python/sglang/srt/function_call/minimax_m2.py` modified +41/-28 (69 lines); hunks: -265,8 +265,11 @@ def parse_streaming_increment(; -304,43 +307,53 @@ def parse_streaming_increment(; symbols: parse_streaming_increment，涉及 `parse_streaming_increment`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_minimax_m2_detector.py` added +99/-0 (99 lines); hunks: -0,0 +1,99; symbols: TestMinimaxM2DetectorStreaming, setUp, _stream, assert_stream_matches_final
  - `python/sglang/srt/function_call/minimax_m2.py` modified +41/-28 (69 lines); hunks: -265,8 +265,11 @@ def parse_streaming_increment(; -304,43 +307,53 @@ def parse_streaming_increment(; symbols: parse_streaming_increment
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_minimax_m2_detector.py
@@ -0,0 +1,99 @@
+import json
+import re
+import unittest
+from sglang.srt.entrypoints.openai.protocol import Function, Tool
+from sglang.srt.function_call.minimax_m2 import MinimaxM2Detector
+from sglang.test.ci.ci_register import register_cpu_ci
diff -- python/sglang/srt/function_call/minimax_m2.py
@@ -265,8 +265,11 @@ def parse_streaming_increment(
-                # Look for function name pattern: <invoke name=name>
-                function_match = re.search(r"<invoke name=\"([^>]+)\">", self._buf)
+                # Look for function name pattern: <invoke name=name>, only before
+                # the section end; the text after it is content.
+                section_end = self._buf.find(self.tool_call_end_token)
+                section = self._buf if section_end == -1 else self._buf[:section_end]
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_minimax_m2_detector.py` added +99/-0
  - runtime: `python/sglang/srt/function_call/minimax_m2.py` modified +41/-28
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_minimax_m2_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47610 - [Fix] pd: Pair MiniMax sparse state by layer id under PP

- 链接: https://github.com/sgl-project/sglang/pull/47610
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/disaggregation/test_mooncake_transfer_batching.py`；关联提交 `5ff04f14f46a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 6 个文件，+185/-19，可读 patch 298 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/disaggregation/test_mooncake_transfer_batching.py` modified +95/-0 (95 lines); hunks: -219,6 +219,101 @@ def copy_bytes(session, blocks):; symbols: copy_bytes, _copy_bytes, _pp_stage_manager, test_pp_stage_pairs_compact_entries_with_decode_by_layer_id，涉及 `copy_bytes, _copy_bytes, _pp_stage_manager`；`python/sglang/srt/mem_cache/static_kv_storage.py` modified +20/-8 (28 lines); hunks: -882,15 +882,13 @@ def _static_owner_region(token_to_kv_pool) -> Region:; -982,16 +980,30 @@ def add(; symbols: _static_owner_region, add，涉及 `_static_owner_region, add`；`python/sglang/srt/mem_cache/memory_pool.py` modified +14/-0 (14 lines); hunks: -6650,10 +6650,18 @@ def get_sparse_kv_buf_infos(self):; -6664,6 +6672,12 @@ def _get_layer_kv_buf_infos(self, *, layer_ids):; symbols: get_sparse_kv_buf_infos, get_kv_layer_ids, get_dense_kv_state_buf_infos, get_dense_kv_state_layer_ids，涉及 `get_sparse_kv_buf_infos, get_kv_layer_ids, get_dense_kv_state_buf_infos`；`python/sglang/srt/disaggregation/nixl/conn.py` modified +6/-5 (11 lines); hunks: -3518,11 +3518,8 @@ def maybe_send_extra(; -3541,7 +3538,11 @@ def maybe_send_extra(; symbols: maybe_send_extra，涉及 `maybe_send_extra`。
- 代码 diff 细节:
  - `test/registered/unit/disaggregation/test_mooncake_transfer_batching.py` modified +95/-0 (95 lines); hunks: -219,6 +219,101 @@ def copy_bytes(session, blocks):; symbols: copy_bytes, _copy_bytes, _pp_stage_manager, test_pp_stage_pairs_compact_entries_with_decode_by_layer_id
  - `python/sglang/srt/mem_cache/static_kv_storage.py` modified +20/-8 (28 lines); hunks: -882,15 +882,13 @@ def _static_owner_region(token_to_kv_pool) -> Region:; -982,16 +980,30 @@ def add(; symbols: _static_owner_region, add
  - `python/sglang/srt/mem_cache/memory_pool.py` modified +14/-0 (14 lines); hunks: -6650,10 +6650,18 @@ def get_sparse_kv_buf_infos(self):; -6664,6 +6672,12 @@ def _get_layer_kv_buf_infos(self, *, layer_ids):; symbols: get_sparse_kv_buf_infos, get_kv_layer_ids, get_dense_kv_state_buf_infos, get_dense_kv_state_layer_ids
  - `python/sglang/srt/disaggregation/nixl/conn.py` modified +6/-5 (11 lines); hunks: -3518,11 +3518,8 @@ def maybe_send_extra(; -3541,7 +3538,11 @@ def maybe_send_extra(; symbols: maybe_send_extra
  - `python/sglang/srt/disaggregation/mooncake/conn.py` modified +5/-5 (10 lines); hunks: -3024,11 +3024,8 @@ def maybe_send_extra(; -3067,7 +3064,10 @@ def maybe_send_extra(; symbols: maybe_send_extra
- 关键代码摘录:

```diff
diff -- test/registered/unit/disaggregation/test_mooncake_transfer_batching.py
@@ -219,6 +219,101 @@ def copy_bytes(session, blocks):
+    @staticmethod
+    def _copy_bytes(session, blocks):
+        for src, dst, length in blocks:
+            ctypes.memmove(dst, src, length)
+        return 0
+    def _pp_stage_manager(self, state, src_layers, src_layer_ids, dst_layers):
diff -- python/sglang/srt/mem_cache/static_kv_storage.py
@@ -882,15 +882,13 @@ def _static_owner_region(token_to_kv_pool) -> Region:
-    from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool
-    # A pool wrapping one token KV view (its other layers hold state), or one
-    # whose main page rows pair by layer id, reports per-entry layer ids for the
-    # peers to pair by.
+    # A pool wrapping one token KV view (its other layers hold state), or a
+    # MiniMax sparse pool whose main KV holds only its sparse layers, reports
diff -- python/sglang/srt/mem_cache/memory_pool.py
@@ -6650,10 +6650,18 @@ def get_sparse_kv_buf_infos(self):
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/disaggregation/test_mooncake_transfer_batching.py` modified +95/-0
  - runtime: `python/sglang/srt/mem_cache/static_kv_storage.py` modified +20/-8; `python/sglang/srt/mem_cache/memory_pool.py` modified +14/-0; `python/sglang/srt/disaggregation/nixl/conn.py` modified +6/-5; `python/sglang/srt/disaggregation/mooncake/conn.py` modified +5/-5
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/disaggregation/test_mooncake_transfer_batching.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52870 - [Refactor] minimax_sparse: Split MiniMax sparse attention into platform/quantization subpackage

- 链接: https://github.com/sgl-project/sglang/pull/52870
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minimax_sparse/__init__.py`, `python/sglang/srt/layers/attention/minimax_sparse/base.py`, `python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse/hybrid_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse/metadata.py` 等 12 个文件；关联提交 `b7b58a515355`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 16 个文件，+2849/-2143，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse/npu_backend.py` added +1158/-0 (1158 lines)；`python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py` added +630/-0 (630 lines)；`python/sglang/srt/layers/attention/minimax_sparse/base.py` added +301/-0 (301 lines)；`test/registered/unit/layers/attention/test_minimax_sparse_subpackage.py` added +249/-0 (249 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse/npu_backend.py` added +1158/-0 (1158 lines)
  - `python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py` added +630/-0 (630 lines)
  - `python/sglang/srt/layers/attention/minimax_sparse/base.py` added +301/-0 (301 lines)
  - `test/registered/unit/layers/attention/test_minimax_sparse_subpackage.py` added +249/-0 (249 lines)
  - `python/sglang/srt/layers/attention/minimax_sparse/rocm_backend.py` added +207/-0 (207 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse/npu_backend.py` added +1158/-0; `python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py` added +630/-0; `python/sglang/srt/layers/attention/minimax_sparse/base.py` added +301/-0; `python/sglang/srt/layers/attention/minimax_sparse/rocm_backend.py` added +207/-0; `python/sglang/srt/layers/attention/minimax_sparse/hybrid_backend.py` added +153/-0; `python/sglang/srt/layers/attention/minimax_sparse/__init__.py` added +92/-0
  - tests: `test/registered/unit/layers/attention/test_minimax_sparse_subpackage.py` added +249/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/attention/test_minimax_sparse_subpackage.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53491 - [Fix] minimax: Cap MSA-v1 decode plan pages at the indexer limit

- 链接: https://github.com/sgl-project/sglang/pull/53491
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py`, `test/registered/unit/models/test_minimax_m31_model.py`；关联提交 `08177d3f96ce`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+46/-1，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_minimax_m31_model.py` modified +41/-0 (41 lines)；`python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py` modified +5/-1 (6 lines)。
- 代码 diff 细节:
  - `test/registered/unit/models/test_minimax_m31_model.py` modified +41/-0 (41 lines)
  - `python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py` modified +5/-1 (6 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_minimax_m31_model.py` modified +41/-0
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py` modified +5/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_minimax_m31_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46397 - [Fix] [AMD] deterministic: Batch-invariant MiniMax sparse-attention decode

- 链接: https://github.com/sgl-project/sglang/pull/46397
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py`, `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py`, `test/registered/amd/test_minimax_sparse_decode_batch_invariant.py`；关联提交 `aa165bd3c8a2`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+259/-11，可读 patch 405 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/test_minimax_sparse_decode_batch_invariant.py` added +178/-0 (178 lines); hunks: -0,0 +1,178; symbols: _deterministic_mode, _pool, _batches, _decode_topk，涉及 `_deterministic_mode, _pool, _batches`；`python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py` modified +50/-2 (52 lines); hunks: -78,6 +78,42 @@ def unit_scale(scale: Optional[float]) -> float:; -235,6 +271,7 @@ def _compare_and_swap(; symbols: unit_scale, _is_deterministic_inference, topk_tie_by_id, grid_batch_size，涉及 `unit_scale, _is_deterministic_inference, topk_tie_by_id`；`python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +27/-8 (35 lines); hunks: -15,8 +15,10; -43,7 +45,7 @@ def _prune_decode_configs(configs, named_args, **kwargs):; symbols: _prune_decode_configs, _decode_score_block_n, _topk_index_partial_kernel，涉及 `_prune_decode_configs, _decode_score_block_n, _topk_index_partial_kernel`；`python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +4/-1 (5 lines); hunks: -13,6 +13,7; -477,7 +478,9 @@ def flash_decode_with_gqa_share_sparse(; symbols: flash_decode_with_gqa_share_sparse，涉及 `flash_decode_with_gqa_share_sparse`。
- 代码 diff 细节:
  - `test/registered/amd/test_minimax_sparse_decode_batch_invariant.py` added +178/-0 (178 lines); hunks: -0,0 +1,178; symbols: _deterministic_mode, _pool, _batches, _decode_topk
  - `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py` modified +50/-2 (52 lines); hunks: -78,6 +78,42 @@ def unit_scale(scale: Optional[float]) -> float:; -235,6 +271,7 @@ def _compare_and_swap(; symbols: unit_scale, _is_deterministic_inference, topk_tie_by_id, grid_batch_size
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +27/-8 (35 lines); hunks: -15,8 +15,10; -43,7 +45,7 @@ def _prune_decode_configs(configs, named_args, **kwargs):; symbols: _prune_decode_configs, _decode_score_block_n, _topk_index_partial_kernel
  - `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +4/-1 (5 lines); hunks: -13,6 +13,7; -477,7 +478,9 @@ def flash_decode_with_gqa_share_sparse(; symbols: flash_decode_with_gqa_share_sparse
- 关键代码摘录:

```diff
diff -- test/registered/amd/test_minimax_sparse_decode_batch_invariant.py
@@ -0,0 +1,178 @@
+"""MiniMax sparse-attention decode sizes its split-K grids (and, on gfx950, the score
+tile) from the batch size. With --enable-deterministic-inference they are sized for a
+fixed batch size instead, so a request's output must not depend on its batch: decode
+one request alone and among other requests, and compare its rows bit for bit.
+"""
+import random
diff -- python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py
@@ -78,6 +78,42 @@ def unit_scale(scale: Optional[float]) -> float:
+# The decode kernels size their split-K grids (and the gfx950 score tile) from the
+# batch size, so a request's reduction order depends on how many requests share its
+# batch. --enable-deterministic-inference sizes them for this batch size instead,
+# whatever the real one.
+DETERMINISTIC_GRID_BATCH_SIZE = 16
+_deterministic_inference = None
diff -- python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py
@@ -15,8 +15,10 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/test_minimax_sparse_decode_batch_invariant.py` added +178/-0
  - runtime: `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py` modified +50/-2; `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py` modified +27/-8; `python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py` modified +4/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/test_minimax_sparse_decode_batch_invariant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51623 - [Fix] minimax-m3: Give the vision tower the `device` the DP encoder reads on an empty rank

- 链接: https://github.com/sgl-project/sglang/pull/51623
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_vl_common.py`, `test/registered/unit/models/test_minimax_m31_model.py`；关联提交 `888fd0801219`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+46/-2，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_minimax_m31_model.py` modified +42/-2 (44 lines)；`python/sglang/srt/models/minimax_vl_common.py` modified +4/-0 (4 lines)。
- 代码 diff 细节:
  - `test/registered/unit/models/test_minimax_m31_model.py` modified +42/-2 (44 lines)
  - `python/sglang/srt/models/minimax_vl_common.py` modified +4/-0 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_minimax_m31_model.py` modified +42/-2
  - runtime: `python/sglang/srt/models/minimax_vl_common.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_minimax_m31_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50338 - [Perf] minimax_m3: Default MXFP8 dense GEMMs to prebuilt CUTLASS outside decode servers

- 链接: https://github.com/sgl-project/sglang/pull/50338
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py`；关联提交 `4d197bcf860a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+8/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` modified +8/-0 (8 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` modified +8/-0 (8 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` modified +8/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51596 - [Perf] [NVIDIA] minimax-m3.1: Overlap the routed-input NVFP4 quant with the router GEMM

- 链接: https://github.com/sgl-project/sglang/pull/51596
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`, `test/registered/unit/models/test_minimax_m31_model.py`；关联提交 `f5fc5e26a30b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+192/-33，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_minimax_m31_model.py` modified +90/-0 (90 lines)；`python/sglang/srt/models/minimax_m3.py` modified +37/-4 (41 lines)。
- 代码 diff 细节:
  - `test/registered/unit/models/test_minimax_m31_model.py` modified +90/-0 (90 lines)
  - `python/sglang/srt/models/minimax_m3.py` modified +37/-4 (41 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_minimax_m31_model.py` modified +90/-0
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +37/-4
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_minimax_m31_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51606 - [Perf] minimax-m3: Leave SMs for the shared experts forked beside MegaMoE

- 链接: https://github.com/sgl-project/sglang/pull/51606
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`；关联提交 `e6c86665c8ab`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+103/-11，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_m3.py` modified +11/-2 (13 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_m3.py` modified +11/-2 (13 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_m3.py` modified +11/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_m3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55451 - [Doc] cookbook: Pin MiniMax-M3.1 MSA install to the Dockerfile's MSA_COMMIT

- 链接: https://github.com/sgl-project/sglang/pull/55451
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`；关联提交 `4769b52701b5`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+3/-2，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +3/-2 (5 lines)。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +3/-2 (5 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +3/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46786 - [Fix] [AMD] deterministic: Use one partition in the MiniMax Gluon sparse prefill

- 链接: https://github.com/sgl-project/sglang/pull/46786
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/gluon_prefill.py`, `test/registered/unit/layers/attention/test_minimax_gluon_prefill_splits.py`；关联提交 `e17d12107ec5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+112/-3，可读 patch 151 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/attention/test_minimax_gluon_prefill_splits.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: _exec, _runtime, TestMinimaxGluonPrefillSplits, _part_nums，涉及 `_exec, _runtime, TestMinimaxGluonPrefillSplits`；`python/sglang/kernels/ops/attention/minimax_sparse/prefill/gluon_prefill.py` modified +23/-3 (26 lines); hunks: -27,6 +27,9; -57,6 +60,18; symbols: _max_part_num, GluonPrefillUnavailableError, can_use_gluon_prefill, _pair_prefill_module，涉及 `_max_part_num, GluonPrefillUnavailableError, can_use_gluon_prefill`；`python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py` modified +8/-0 (8 lines); hunks: -114,6 +114,14 @@ def grid_batch_size(batch_size: int) -> int:; symbols: grid_batch_size, batch_invariant_prefill，涉及 `grid_batch_size, batch_invariant_prefill`。
- 代码 diff 细节:
  - `test/registered/unit/layers/attention/test_minimax_gluon_prefill_splits.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: _exec, _runtime, TestMinimaxGluonPrefillSplits, _part_nums
  - `python/sglang/kernels/ops/attention/minimax_sparse/prefill/gluon_prefill.py` modified +23/-3 (26 lines); hunks: -27,6 +27,9; -57,6 +60,18; symbols: _max_part_num, GluonPrefillUnavailableError, can_use_gluon_prefill, _pair_prefill_module
  - `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py` modified +8/-0 (8 lines); hunks: -114,6 +114,14 @@ def grid_batch_size(batch_size: int) -> int:; symbols: grid_batch_size, batch_invariant_prefill
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/attention/test_minimax_gluon_prefill_splits.py
@@ -0,0 +1,81 @@
+import unittest
+from types import SimpleNamespace
+from unittest import mock
+from sglang.test.ci.ci_register import register_cpu_ci
+from sglang.test.test_utils import CustomTestCase
+register_cpu_ci(est_time=5, suite="base-a-test-cpu")
diff -- python/sglang/kernels/ops/attention/minimax_sparse/prefill/gluon_prefill.py
@@ -27,6 +27,9 @@
+from sglang.kernels.ops.attention.minimax_sparse.common.utils import (
+    batch_invariant_prefill,
+)
@@ -57,6 +60,18 @@
+# One partition keeps a request's reduction order the same in every forward.
+_BATCH_INVARIANT_PART_NUM = 1
diff -- python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py
@@ -114,6 +114,14 @@ def grid_batch_size(batch_size: int) -> int:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/attention/test_minimax_gluon_prefill_splits.py` added +81/-0
  - runtime: `python/sglang/kernels/ops/attention/minimax_sparse/prefill/gluon_prefill.py` modified +23/-3; `python/sglang/kernels/ops/attention/minimax_sparse/common/utils.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/attention/test_minimax_gluon_prefill_splits.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54733 - [Perf] [NVIDIA] minimax-m3: Add an early-release instantiation of the decode radix top-k

- 链接: https://github.com/sgl-project/sglang/pull/54733
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh`, `python/sglang/kernels/ops/attention/minimax_decode_topk.py`, `test/registered/kernels/ops/attention/test_minimax_decode_topk.py`；关联提交 `36db012c3e2d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+68/-15，可读 patch 182 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +36/-8 (44 lines); hunks: -590,7 +590,19 @@ inline uint32_t topk_bucket_for(int max_seqblock) {; -611,13 +623,17 @@ __global__ void minimax_decode_topk_block_kernel(；`python/sglang/kernels/ops/attention/minimax_decode_topk.py` modified +20/-1 (21 lines); hunks: -50,13 +50,29 @@ def _jit_module(seq_dtype: torch.dtype) -> Module:; -80,7 +96,10 @@ def minimax_decode_topk(; symbols: _jit_module, _jit_module_early_release, minimax_decode_topk，涉及 `_jit_module, _jit_module_early_release, minimax_decode_topk`；`test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +12/-6 (18 lines); hunks: -118,12 +118,14 @@ def test_decode_topk_adversarial(kind):; -133,22 +135,26 @@ def test_decode_topk_ties_pick_lowest_ids(nb, levels):; symbols: test_decode_topk_adversarial, test_decode_topk_ties_pick_lowest_ids, test_decode_topk_small_num_blocks，涉及 `test_decode_topk_adversarial, test_decode_topk_ties_pick_lowest_ids, test_decode_topk_small_num_blocks`。
- 代码 diff 细节:
  - `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +36/-8 (44 lines); hunks: -590,7 +590,19 @@ inline uint32_t topk_bucket_for(int max_seqblock) {; -611,13 +623,17 @@ __global__ void minimax_decode_topk_block_kernel(
  - `python/sglang/kernels/ops/attention/minimax_decode_topk.py` modified +20/-1 (21 lines); hunks: -50,13 +50,29 @@ def _jit_module(seq_dtype: torch.dtype) -> Module:; -80,7 +96,10 @@ def minimax_decode_topk(; symbols: _jit_module, _jit_module_early_release, minimax_decode_topk
  - `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +12/-6 (18 lines); hunks: -118,12 +118,14 @@ def test_decode_topk_adversarial(kind):; -133,22 +135,26 @@ def test_decode_topk_ties_pick_lowest_ids(nb, levels):; symbols: test_decode_topk_adversarial, test_decode_topk_ties_pick_lowest_ids, test_decode_topk_small_num_blocks
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh
@@ -590,7 +590,19 @@ inline uint32_t topk_bucket_for(int max_seqblock) {
-template <typename SeqLenT, bool kUsePDL, typename TopKTrait, uint32_t kMaxBlocks = TopKTrait::kMaxNumBlocks>
+//
+// kEarlyRelease (block-id output only): a trivial row reads no score, so it emits
+// its identity list and exits before waiting on the score producer; a selecting
+// CTA triggers its programmatic dependents right after that wait, so a PDL-launched
+// consumer starts its producer-independent prologue while the selection runs (its
diff -- python/sglang/kernels/ops/attention/minimax_decode_topk.py
@@ -50,13 +50,29 @@ def _jit_module(seq_dtype: torch.dtype) -> Module:
+@cache_once
+def _jit_module_early_release(seq_dtype: torch.dtype) -> Module:
+    # SeqLenT, kUsePDL, kEarlyRelease = true (block-id output only)
+    args = make_cpp_args(seq_dtype, is_arch_support_pdl(), True)
+    return load_jit(
+        "minimax_decode_topk_early_release",
diff -- test/registered/kernels/ops/attention/test_minimax_decode_topk.py
@@ -118,12 +118,14 @@ def test_decode_topk_adversarial(kind):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh` modified +36/-8; `python/sglang/kernels/ops/attention/minimax_decode_topk.py` modified +20/-1
  - tests: `test/registered/kernels/ops/attention/test_minimax_decode_topk.py` modified +12/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_minimax_decode_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53336 - [Feat] minimax_m3_vl: Support `--language-model-only`

- 链接: https://github.com/sgl-project/sglang/pull/53336
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `python/sglang/srt/models/minimax_m3_vl.py`, `test/registered/unit/models/test_minimax_m3_vl_language_model_only.py`；关联提交 `ad6b27cbf7ce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+521/-14，可读 patch 618 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_minimax_m3_vl_language_model_only.py` added +473/-0 (473 lines); hunks: -0,0 +1,473; symbols: _resolve_language_model_only, _raised, _vision_tower_stub, _model_stub，涉及 `_resolve_language_model_only, _raised, _vision_tower_stub`；`python/sglang/srt/models/minimax_m3_vl.py` modified +26/-14 (40 lines); hunks: -91,6 +91,7 @@ def __init__(; -110,19 +111,21 @@ def __init__(; symbols: __init__, load_weights，涉及 `__init__, load_weights`；`docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +5/-0 (5 lines); hunks: -55,6 +55,11 @@ import { benchmarks } from "/src/snippets/configs/MiniMaxAI/m...。
- 代码 diff 细节:
  - `test/registered/unit/models/test_minimax_m3_vl_language_model_only.py` added +473/-0 (473 lines); hunks: -0,0 +1,473; symbols: _resolve_language_model_only, _raised, _vision_tower_stub, _model_stub
  - `python/sglang/srt/models/minimax_m3_vl.py` modified +26/-14 (40 lines); hunks: -91,6 +91,7 @@ def __init__(; -110,19 +111,21 @@ def __init__(; symbols: __init__, load_weights
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +5/-0 (5 lines); hunks: -55,6 +55,11 @@ import { benchmarks } from "/src/snippets/configs/MiniMaxAI/m...
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_minimax_m3_vl_language_model_only.py
@@ -0,0 +1,473 @@
+# Copyright 2023-2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/models/minimax_m3_vl.py
@@ -91,6 +91,7 @@ def __init__(
+        self.language_model_only = config.language_model_only
@@ -110,19 +111,21 @@ def __init__(
-        # Vision model skips quantization: CLIP dimensions (head_dim=80) are not
-        # compatible with MXFP8 kernel alignment requirements (128).
-        self.vision_tower = MiniMaxVLVisionModel(
-            config=vision_config,
diff -- docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx
@@ -55,6 +55,11 @@ import { benchmarks } from "/src/snippets/configs/MiniMaxAI/minimax-m3-benchmark
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_minimax_m3_vl_language_model_only.py` added +473/-0
  - runtime: `python/sglang/srt/models/minimax_m3_vl.py` modified +26/-14
  - docs: `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +5/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_minimax_m3_vl_language_model_only.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53219 - [Fix] minimax-m3: Build the MSA-v1 page table with one 2-D gather

- 链接: https://github.com/sgl-project/sglang/pull/53219
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py`；关联提交 `293c6208a71c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-1，可读 patch 11 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py` modified +3/-1 (4 lines); hunks: -225,7 +225,9 @@ def build_msa_v1_page_table(; symbols: build_msa_v1_page_table，涉及 `build_msa_v1_page_table`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py` modified +3/-1 (4 lines); hunks: -225,7 +225,9 @@ def build_msa_v1_page_table(; symbols: build_msa_v1_page_table
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py
@@ -225,7 +225,9 @@ def build_msa_v1_page_table(
-    slots = req_to_token[req_pool_indices.long()][:, columns]
+    # One 2-D gather: req_to_token[rows][:, columns] would first copy whole
+    # context-length rows (64 GiB for the 1M-context extend-autotune batch).
+    slots = req_to_token[req_pool_indices.long()[:, None], columns[None, :]]
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55633 - [CI] [AMD] nightly-benchmark: Add MiniMax-M3 to the fixed-length bench on MI35x

- 状态/时间: merged / 2026-12-08T00:52:17Z

AMD nightly 增加 MI35x 上 TP4 的 MiniMax-M3 定长测试，分别运行 MXFP4 和 MXFP8。两条任务使用各自服务启动参数并接入性能测试框架。对照不同 nightly 时应固定输入输出长度、KV dtype、模型精度及 TP。

`suite="nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench",` · [改动源码: `test/registered/amd/perf/mi35x/test_minimax_m3_mxfp4_fixed_length_bench_mi35x.py`](https://github.com/sgl-project/sglang/blob/9241f85d054f83213046343b2f7510ec5165ff1f/test/registered/amd/perf/mi35x/test_minimax_m3_mxfp4_fixed_length_bench_mi35x.py) · [完整补丁 230 行，3 个文件，+196/−3](https://github.com/sgl-project/sglang/pull/55633/files)

### PR #55095 - [Fix] [NVIDIA] minimax_m3: Run MSA-v1 NVFP4 decode on SM107 (Rubin)

- 链接: https://github.com/sgl-project/sglang/pull/55095
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/jit/csrc/minimax/msa_v1/attn/dequant.cuh`, `python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py`, `test/registered/unit/layers/attention/test_minimax_msa_v1_qmul4_capability.py`, `test/registered/unit/layers/attention/test_minimax_sparse_nvfp4_idle.py` 等 6 个文件；关联提交 `aedbce50b76b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+153/-13，可读 patch 272 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/attention/test_minimax_msa_v1_qmul4_capability.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: _value_or_raise, TestMSAV1QMUL4PrefillCapability, _prefill_capability, probe，涉及 `_value_or_raise, TestMSAV1QMUL4PrefillCapability, _prefill_capability`；`python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py` modified +22/-8 (30 lines); hunks: -19,6 +19,7; -69,11 +70,24 @@ def __init__(self, runner):; symbols: __init__, _prepare_msa_v1_decode_plan，涉及 `__init__, _prepare_msa_v1_decode_plan`；`python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py` modified +25/-0 (25 lines); hunks: -194,6 +194,31 @@ def msa_v1_qmul4_decode_capability() -> tuple[bool, str | N...; symbols: msa_v1_qmul4_decode_capability, msa_v1_qmul4_prefill_capability, _require_available，涉及 `msa_v1_qmul4_decode_capability, msa_v1_qmul4_prefill_capability, _require_available`；`test/registered/unit/models/test_minimax_m31_model.py` modified +2/-2 (4 lines); hunks: -391,7 +391,7 @@ def refresh(; -454,7 +454,7 @@ def refresh(self, **kwargs):; symbols: refresh，涉及 `refresh`。
- 代码 diff 细节:
  - `test/registered/unit/layers/attention/test_minimax_msa_v1_qmul4_capability.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: _value_or_raise, TestMSAV1QMUL4PrefillCapability, _prefill_capability, probe
  - `python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py` modified +22/-8 (30 lines); hunks: -19,6 +19,7; -69,11 +70,24 @@ def __init__(self, runner):; symbols: __init__, _prepare_msa_v1_decode_plan
  - `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py` modified +25/-0 (25 lines); hunks: -194,6 +194,31 @@ def msa_v1_qmul4_decode_capability() -> tuple[bool, str | N...; symbols: msa_v1_qmul4_decode_capability, msa_v1_qmul4_prefill_capability, _require_available
  - `test/registered/unit/models/test_minimax_m31_model.py` modified +2/-2 (4 lines); hunks: -391,7 +391,7 @@ def refresh(; -454,7 +454,7 @@ def refresh(self, **kwargs):; symbols: refresh
  - `test/registered/unit/layers/attention/test_minimax_sparse_nvfp4_idle.py` modified +2/-1 (3 lines); hunks: -51,7 +51,8 @@ def test_prefill_with_prefix_does_not_need_cpu_sequence_length...; symbols: test_prefill_with_prefix_does_not_need_cpu_sequence_lengths
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/attention/test_minimax_msa_v1_qmul4_capability.py
@@ -0,0 +1,92 @@
+"""CPU unit test for the MSA-v1 QMUL4 prefill/decode capability split.
+Q8KV4 decode has an FP16 dequant fallback for targets whose NVCC rejects the QMUL4
+PTX (sm_107a); Q8KV4 prefill does not. ``msa_v1_qmul4_prefill_capability`` therefore
+probes MSA's dequant mode on SM107 only, and otherwise equals the decode capability.
+The decode capability, target arch and MSA probe are mocked, so this needs no GPU
+and no MSA install.
diff -- python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py
@@ -19,6 +19,7 @@
+    msa_v1_qmul4_prefill_capability,
@@ -69,11 +70,24 @@ def __init__(self, runner):
-        self._msa_v1_qmul4_available, self.qmul4_unavailable_reason = (
+        self._msa_v1_q8kv4_decode_available, self.qmul4_unavailable_reason = (
+        # Q8KV4 prefill needs the QMUL4 PTX; Q8KV4 decode has an FP16 dequant fallback
+        # (SM107), so prefill can drop to Q8KV8 while decode stays on Q8KV4.
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py
@@ -194,6 +194,31 @@ def msa_v1_qmul4_decode_capability() -> tuple[bool, str | None]:
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/attention/test_minimax_msa_v1_qmul4_capability.py` added +92/-0; `test/registered/unit/models/test_minimax_m31_model.py` modified +2/-2; `test/registered/unit/layers/attention/test_minimax_sparse_nvfp4_idle.py` modified +2/-1
  - runtime: `python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py` modified +22/-8; `python/sglang/srt/layers/attention/minimax_sparse_ops/msa_plan.py` modified +25/-0; `python/sglang/kernels/jit/csrc/minimax/msa_v1/attn/dequant.cuh` modified +4/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/attention/test_minimax_msa_v1_qmul4_capability.py`, `test/registered/unit/models/test_minimax_m31_model.py`, `test/registered/unit/layers/attention/test_minimax_sparse_nvfp4_idle.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55234 - [Perf] [NVIDIA] minimax-m3: SM90 FP8-KV sparse prefill block selection kernels

- 链接: https://github.com/sgl-project/sglang/pull/55234
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py`, `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py`；关联提交 `351ae68f0d4f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+1329/-0，可读 patch 1332 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: UnionTileFp8Scratch, _spec, _launch_hooked, _launch，涉及 `UnionTileFp8Scratch, _spec, _launch_hooked`；`python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py` added +425/-0 (425 lines); hunks: -0,0 +1,425; symbols: _wrap_slot, _locate, _score_kernel, _row_keys，涉及 `_wrap_slot, _locate, _score_kernel`；`test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py` added +399/-0 (399 lines); hunks: -0,0 +1,399; symbols: _pool, _queries, _block_scores, _boundary_ties，涉及 `_pool, _queries, _block_scores`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: UnionTileFp8Scratch, _spec, _launch_hooked, _launch
  - `python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py` added +425/-0 (425 lines); hunks: -0,0 +1,425; symbols: _wrap_slot, _locate, _score_kernel, _row_keys
  - `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py` added +399/-0 (399 lines); hunks: -0,0 +1,399; symbols: _pool, _queries, _block_scores, _boundary_ties
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py
@@ -0,0 +1,505 @@
+"""MiniMax-M3.1 sparse prefill block selection over an FP8 (e4m3) index-K cache for SM90.
+Indexer + top-k of one prefill call for bf16 index Q and a float8_e4m3fn index K at
+unit scale (the stored value is the value), 1 index head, head dim 128, page = sparse
+block = 128 tokens, top-16 blocks with the query's own block forced (init 0, local
+1), max block score, block_size_q 1, contexts up to 140000 tokens
+(``MAX_CONTEXT_TOKENS`` is the coverage bound). Index K widens to bf16 exactly (bf16
diff -- python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py
@@ -0,0 +1,425 @@
+"""Triton kernels of ``union_tile_fp8_sm90`` (FP8-cache MiniMax-M3.1 sparse prefill, SM90).
+The contract, dispatch and launch chain are documented in ``union_tile_fp8_sm90``;
+these are launched only from there. Scalars that vary per batch (request count,
+query-group counts, cache size) are not specialized, nor is the
+alignment of the per-request metadata, so a kernel's compiled variants follow from
+its constexprs and per-server constants alone (``union_tile_fp8_precompile``).
diff -- test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py
@@ -0,0 +1,399 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py` added +505/-0; `python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py` added +425/-0
  - tests: `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py` added +399/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #56718 - [Doc] [NPU] cookbook: add cookbook for MiniMax-M3

- 链接: https://github.com/sgl-project/sglang/pull/56718
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`；关联提交 `7c7718f1deea`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+184/-2，可读 patch 293 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +80/-1 (81 lines); hunks: -10,21 +10,24; -36,12 +39,20 @@ export const config = {；`docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +72/-1 (73 lines); hunks: -10,7 +10,7 @@ modalities: [text]; -43,6 +43,17 @@ Unlike the retired M3 dev images, the release image does **no...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +80/-1 (81 lines); hunks: -10,21 +10,24; -36,12 +39,20 @@ export const config = {
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +72/-1 (73 lines); hunks: -10,7 +10,7 @@ modalities: [text]; -43,6 +43,17 @@ Unlike the retired M3 dev images, the release image does **no...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx
@@ -10,21 +10,24 @@
+// Ascend NPU (A3 Series) serves the ModelSlim W8A8 build
+// (Eco-Tech/MiniMax-M3-w8a8) with EAGLE3 on one node's 16 dies. See §2.5.
-  supportedHardware: ["b200", "b300", "gb200", "gb300", "mi300x", "mi325x", "mi350x", "mi355x", "h200"],
+  supportedHardware: ["b200", "b300", "gb200", "gb300", "mi300x", "mi325x", "mi350x", "mi355x", "h200", "a3"],
+    { id: "w8a8", label: "W8A8" },
@@ -36,12 +39,20 @@ export const config = {
diff -- docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx
@@ -10,7 +10,7 @@ modalities: [text]
-For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The two paths below match the **Python / Docker** toggle i
+For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The two paths below match the **Python / Docker** toggle i
@@ -43,6 +43,17 @@ Unlike the retired M3 dev images, the release image does **not** bundle MiniMax'
+<Tab title="Ascend A3">
+'''bash Command
+docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.0.0-a3-20260901.post1
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +80/-1; `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +72/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`, `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #54357 - [Perf] MiniMax-M3: Run the vision patch embedding through Conv3dLayer

- 链接: https://github.com/sgl-project/sglang/pull/54357
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_vl_common.py`；关联提交 `71bb569289aa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-1，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/minimax_vl_common.py` modified +4/-1 (5 lines); hunks: -17,6 +17,7; -250,7 +251,9 @@ def __init__(self, config: CLIPVisionConfig):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/minimax_vl_common.py` modified +4/-1 (5 lines); hunks: -17,6 +17,7; -250,7 +251,9 @@ def __init__(self, config: CLIPVisionConfig):; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/minimax_vl_common.py
@@ -17,6 +17,7 @@
+from sglang.srt.layers.conv import Conv3dLayer
@@ -250,7 +251,9 @@ def __init__(self, config: CLIPVisionConfig):
-        self.patch_embedding = nn.Conv3d(
+        # These non-overlapping patches are equivalent to unfold + linear and
+        # avoid MIOpen's per-batch-size convolution search on ROCm.
+        self.patch_embedding = Conv3dLayer(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/minimax_vl_common.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/minimax_vl_common.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57304 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3-Flash GB300 megakernel, MiniMax-M3.1-Flash GB300 Dynamo, Qwen3.8 B200 Dynamo agg)

- 链接: https://github.com/sgl-project/sglang/pull/57304
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `ddaf8161086f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2442/-1012，可读 patch 5107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +629/-501 (1130 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +629/-501 (1130 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx
@@ -1,16 +1,31 @@
-// (SemiAnalysisAI/InferenceX main@303f14b87bbe plus open PRs #5312, #5346, #5371, #5417, #5418, #5419, #5460), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ccea2e536c2d plus open PRs #5312, #5346, #5417, #5418, #5419, #5488, #5490, #5506, #5516), with SA-specific settings removed.
- "generatedOn": "2026-12-09",
+ "generatedOn": "2026-12-11",
-  "main": "303f14b87bbea23e4d04e1846bc8b862f36e50c7",
+  "main": "ccea2e536c2daeef06647ab8626ca0f4975c4470",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx` modified +629/-501
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/MiniMaxAI/minimax-m3.1.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47633 - [Feat] minimax-m3: Serve M3.1 NVFP4 MoE with DeepEP low-latency NVFP4 dispatch and CuteDSL masked GEMM

- 链接: https://github.com/sgl-project/sglang/pull/47633
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`, `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py`, `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py`, `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py`；关联提交 `dd93fc66f723`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+664/-135，可读 patch 1247 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py` modified +120/-5 (125 lines); hunks: -14,7 +14,11; -121,7 +125,7 @@ def get_quant_method(self, layer: torch.nn.Module, prefix: s...; symbols: get_quant_method, MiniMaxM3Nvfp4MoE, __init__, create_moe_runner，涉及 `get_quant_method, MiniMaxM3Nvfp4MoE, __init__`；`test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py` modified +270/-40 (310 lines); hunks: -1,32 +1,58; -35,38 +61,63 @@ def _quantize(w):; symbols: _dequant, _quantize, _fake_quant_per_token, _fp4_static，涉及 `_dequant, _quantize, _fake_quant_per_token`；`python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` modified +6/-0 (6 lines); hunks: -124,6 +124,12 @@ def _minimax_m3_overrides(server_args: Any, hf_config: Any)...; symbols: _minimax_m3_overrides，涉及 `_minimax_m3_overrides`；`docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +1/-0 (1 lines); hunks: -115,6 +115,7 @@ import { agentx } from "/src/snippets/agentx/MiniMaxAI/minim...。
- 代码 diff 细节:
  - `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py` modified +120/-5 (125 lines); hunks: -14,7 +14,11; -121,7 +125,7 @@ def get_quant_method(self, layer: torch.nn.Module, prefix: s...; symbols: get_quant_method, MiniMaxM3Nvfp4MoE, __init__, create_moe_runner
  - `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py` modified +270/-40 (310 lines); hunks: -1,32 +1,58; -35,38 +61,63 @@ def _quantize(w):; symbols: _dequant, _quantize, _fake_quant_per_token, _fp4_static
  - `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` modified +6/-0 (6 lines); hunks: -124,6 +124,12 @@ def _minimax_m3_overrides(server_args: Any, hf_config: Any)...; symbols: _minimax_m3_overrides
  - `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +1/-0 (1 lines); hunks: -115,6 +115,7 @@ import { agentx } from "/src/snippets/agentx/MiniMaxAI/minim...
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py
@@ -14,7 +14,11 @@
-from sglang.srt.layers.quantization.utils import is_layer_skipped
+from sglang.srt.layers.quantization.utils import (
+    is_layer_skipped,
+    replace_parameter,
+    swizzle_blockscale,
+)
diff -- test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py
@@ -1,32 +1,58 @@
-"""M3.1 NVFP4 experts on flashinfer_trtllm_routed, alone and under MegaMoE prefill."""
+"""M3.1 NVFP4 experts on flashinfer_trtllm_routed, MegaMoE prefill, and flashinfer_cutedsl."""
+from typing import Optional
-# Import quantization before flashinfer_trtllm; the reverse is a circular import.
+# Import quantization before the MoE runners; the reverse is a circular import.
-from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
diff -- python/sglang/srt/arg_groups/model_overrides/minimax_m3.py
@@ -124,6 +124,12 @@ def _minimax_m3_overrides(server_args: Any, hf_config: Any) -> dict:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py` modified +120/-5; `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py` modified +6/-0
  - tests: `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py` modified +270/-40
  - docs: `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/moe/test_minimax_m31_nvfp4_trtllm_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #56354 - [Perf] [NVIDIA] minimax_m3: Route and stage the NVFP4 MegaMoE inputs in one launch

- 链接: https://github.com/sgl-project/sglang/pull/56354
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_m3.py`；关联提交 `ab05fea25404`
- 自动提取（不是人工审计）: GitHub files API，8 个文件，+1287/-75，可读补丁 1524 行。

- `python/sglang/srt/models/minimax_m3.py` modified +131/-2 (133 lines); hunks: -497,6 +497,14 @@ def __init__(; -573,6 +581,7 @@ def forward_mega_moe(; symbols: __init__, forward_mega_moe

```diff
diff -- python/sglang/srt/models/minimax_m3.py
@@ -497,6 +497,14 @@ def __init__(
+        # MegaMoE routes and stages its inputs in one launch wherever the layer
+        # allows it, else runs the top-k kernel, its padding mask and the
+        # pre-dispatch. None: allowed, pending the expert format, which is known
+        # once the weights are processed (the first MegaMoE forward resolves it).
+        # _route_and_stage_mega_moe checks the per-batch inputs.
+        self.mega_moe_fused_routing = (
```

### PR #54194 - [Feat] sglang-processor: Render MiniMax-M3 image chats with one placeholder per image

- 链接: https://github.com/sgl-project/sglang/pull/54194
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/sglang-processor/src/render/models/minimax_m3.rs`, `rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json`, `rust/sglang-processor/tests/fixtures/parity/minimax-m3.json`, `rust/sglang-processor/tests/minimax_m3_images.rs`；关联提交 `1b2eb5b1519d`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+534/-75，可读补丁 928 行。

- `rust/sglang-processor/src/render/models/minimax_m3.rs` modified +260/-9 (269 lines); hunks: -40,7 +40,15 @@ const THINKING_TYPES: &[&str] = &["adaptive", "enabled", "dis...; -62,11 +70,16 @@ pub(crate) fn render(
- `rust/sglang-processor/tests/minimax_m3_images.rs` added +127/-0 (127 lines); hunks: -0,0 +1,127
- `rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json` modified +18/-7 (25 lines); hunks: -1,4 +1,4; -63,7 +63,7
- `rust/sglang-processor/tests/fixtures/parity/minimax-m3.json` modified +18/-7 (25 lines); hunks: -1,4 +1,4; -63,7 +63,7

```diff
diff -- rust/sglang-processor/src/render/models/minimax_m3.rs
@@ -40,7 +40,15 @@ const THINKING_TYPES: &[&str] = &["adaptive", "enabled", "disabled"];
-const MEDIA_PARTS: &[&str] = &["image_url", "input_image", "video_url", "audio_url"];
+const MEDIA_PARTS: &[&str] = &[
+    "image_url",
+    "input_image",
+    "video_url",
+    "audio_url",
diff -- rust/sglang-processor/tests/minimax_m3_images.rs
@@ -0,0 +1,127 @@
+//! MiniMax-M3 image chats render as SGLang does for reasoning history, and fall
+//! back when a text input spells the image placeholder.
+#![cfg(feature = "render")]
+use std::collections::HashMap;
+use std::path::Path;
+use serde_json::{Value, json};
diff -- rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json
@@ -1,4 +1,4 @@
```

### PR #54200 - [Fix] [AMD] minimax: Stop the qk-norm/RoPE cache kernel from compiling per batch shape

- 链接: https://github.com/sgl-project/sglang/pull/54200
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py`, `test/registered/kernels/ops/attention/test_minimax_m3_qk_norm_rope.py`；关联提交 `ffa9da935590`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+58/-2，可读补丁 88 行。

- `test/registered/kernels/ops/attention/test_minimax_m3_qk_norm_rope.py` modified +52/-1 (53 lines); hunks: -6,7 +6,7; -17,6 +17,7; symbols: test_sparse_cache_kernel_matches_the_per_head_kernel_on_a_prefill_chunk, test_sparse_cache_kernel_compiles_once_across_batch_shapes, launch
- `python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py` modified +6/-1 (7 lines); hunks: -1064,7 +1064,12 @@ def _sparse_qk_index_gemma_rmsnorm_rope_cache_kernel(; symbols: _sparse_qk_index_gemma_rmsnorm_rope_cache_kernel, _sparse_qk_index_gemma_rmsnorm_rope_cache_tiled_kernel

```diff
diff -- test/registered/kernels/ops/attention/test_minimax_m3_qk_norm_rope.py
@@ -6,7 +6,7 @@
-from sglang.srt.utils import is_hip
+from sglang.srt.utils import is_gfx95_supported, is_hip
@@ -17,6 +17,7 @@
+    _sparse_qk_index_gemma_rmsnorm_rope_cache_tiled_kernel,
@@ -468,6 +469,56 @@ def test_sparse_cache_kernel_matches_the_per_head_kernel_on_a_prefill_chunk():
+@pytest.mark.skipif(
diff -- python/sglang/kernels/ops/attention/minimax_m3_qk_norm_rope.py
@@ -1064,7 +1064,12 @@ def _sparse_qk_index_gemma_rmsnorm_rope_cache_kernel(
-@triton.jit
+# num_tokens and positions/loc only feed masks and row loads; specializing on
+# them recompiles mid-serving for new batch sizes and unaligned slice offsets.
+@triton.jit(
+    do_not_specialize=["num_tokens"],
+    do_not_specialize_on_alignment=["positions_ptr", "loc_ptr"],
```

### PR #54128 - [Perf] [AMD] MiniMax-M3: Run the vision tower's unquantized linear with F.linear

- 链接: https://github.com/sgl-project/sglang/pull/54128
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/minimax_vl_common.py`；关联提交 `f78939950d2b`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+11/-0，可读补丁 39 行。

- `python/sglang/srt/models/minimax_vl_common.py` modified +6/-0 (6 lines); hunks: -24,6 +24,7; -806,6 +807,11 @@ def __init__(; symbols: __init__

```diff
diff -- python/sglang/srt/models/minimax_vl_common.py
@@ -24,6 +24,7 @@
+    LinearBase,
@@ -806,6 +807,11 @@ def __init__(
+        # Skip AITER: FlyDSL is slow on new image sizes and adds host time per call.
+        # TODO(aiter#9069): remove once ROCm/aiter#9069 is in the aiter pin
+        for module in self.modules():
+            if isinstance(module, LinearBase):
```

### PR #56400 - [Perf] [AMD] minimax: Keep custom all-reduce on for the M3.1 Quark export on gfx942

- 链接: https://github.com/sgl-project/sglang/pull/56400
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/minimax_m3_hip.py`, `test/registered/unit/test_minimax_m3_gfx942_custom_all_reduce.py`；关联提交 `e29f3e61d097`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+74/-1，可读补丁 97 行。

- `test/registered/unit/test_minimax_m3_gfx942_custom_all_reduce.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: _keeps_custom_all_reduce, TestMiniMaxM3Gfx942CustomAllReduce, test_m31_quark_keeps_custom_all_reduce_within_kv_heads, test_attention_tp_past_kv_heads_keeps_nccl
- `python/sglang/srt/arg_groups/model_overrides/minimax_m3_hip.py` modified +17/-1 (18 lines); hunks: -72,14 +72,30 @@ def rocm_overrides(; symbols: rocm_overrides

```diff
diff -- test/registered/unit/test_minimax_m3_gfx942_custom_all_reduce.py
@@ -0,0 +1,56 @@
+"""On gfx942 the MiniMax-M3.1 Quark export keeps custom all-reduce within its KV heads."""
+from sglang.test.ci.ci_register import register_cpu_ci
+register_cpu_ci(est_time=2, suite="base-a-test-cpu")
+import unittest
+from types import SimpleNamespace
+from sglang.srt.arg_groups.model_overrides import minimax_m3_hip
diff -- python/sglang/srt/arg_groups/model_overrides/minimax_m3_hip.py
@@ -72,14 +72,30 @@ def rocm_overrides(
-    export are measured faster with it at equal accuracy; MXFP8 is not."""
+    export are measured faster with it at equal accuracy; MXFP8 is not. On gfx942 the
+    M3.1 Quark export is measured faster with it too, at an attention TP within its KV
+    heads; past that it keeps NCCL as before."""
+    elif (
+        get_platform().is_gfx942
```

### PR #58369 - [Doc] cookbook: Offer DSpark for MiniMax-M3.1-Flash on H200

- 链接: https://github.com/sgl-project/sglang/pull/58369
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx`, `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx`；关联提交 `88a22f5d6634`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+15/-4，可读补丁 47 行。

- `docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx` modified +8/-4 (12 lines); hunks: -70,7 +70,8 @@ const cfg = {; -177,7 +178,8 @@ const cfg = {
- `docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx` modified +7/-0 (7 lines); hunks: -140,6 +140,13 @@ The B300 **Low-Latency** recipe serves batch-size-1 decode...

```diff
diff -- docs/src/snippets/configs/MiniMaxAI/minimax-m3.1.jsx
@@ -70,7 +70,8 @@ const cfg = {
-  // place and adds its draft flag. H200 runs without speculation and hides the row.
+  // place and adds its draft flag. The H200 cells run without speculation and hide the
+  // row; the Playground's Speculative card turns DSpark on there.
@@ -177,7 +178,8 @@ const cfg = {
-    // DSpark: Blackwell or AMD gfx950; Hopper is rejected. DFlash2: Blackwell only,
+    // DSpark: Blackwell, H200 or AMD gfx950. On H200 it has been measured at --tp 8,
diff -- docs/cookbook/autoregressive/MiniMax/MiniMax-M3.1.mdx
@@ -140,6 +140,13 @@ The B300 **Low-Latency** recipe serves batch-size-1 decode through the MSA-V1 Mo
+<a id="h200-tips" />
+### NVIDIA H200
+- **DSpark.** The H200 recipes run without speculative decoding. To turn it on, start from **Balanced** and pick **DSpark** in the Speculative card of the [Playground](#playground
+- DFlash2 needs Blackwell; the server rejects it on H200.
```

### PR #55236 - [Perf] [NVIDIA] minimax-m3: SM90 FP8-KV sparse prefill attention, dense paths

- 链接: https://github.com/sgl-project/sglang/pull/55236
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py`, `python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py`, `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py`；关联提交 `2ec2a9f7383f`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+985/-225，可读补丁 1651 行。

- `python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py` modified +433/-99 (532 lines); hunks: -1,15 +1,18; -19,21 +22,29; symbols: UnionTileFp8Scratch, _num_sms, UnionTileFp8Plan, _plan_numels
- `python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py` modified +333/-11 (344 lines); hunks: -2,14 +2,18; -51,6 +55,21 @@ def _locate(cu_seqlens, n_req, x, G_: tl.constexpr, BY_TILE:...; symbols: _locate, _write_tile_map, _score_kernel, _row_keys
- `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py` modified +210/-115 (325 lines); hunks: -1,27 +1,27; -31,10 +31,13; symbols: _fp8_caches, _sparse_attention_ref, _assert_fp8_match, _prefill_row_meta

```diff
diff -- python/sglang/kernels/ops/attention/minimax_sparse/prefill/union_tile_fp8_sm90.py
@@ -1,15 +1,18 @@
-"""MiniMax-M3.1 sparse prefill block selection over an FP8 (e4m3) index-K cache for SM90.
-Indexer + top-k of one prefill call for bf16 index Q and a float8_e4m3fn index K at
-unit scale (the stored value is the value), 1 index head, head dim 128, page = sparse
-block = 128 tokens, top-16 blocks with the query's own block forced (init 0, local
-1), max block score, block_size_q 1, contexts up to 140000 tokens
-(``MAX_CONTEXT_TOKENS`` is the coverage bound). Index K widens to bf16 exactly (bf16
diff -- python/sglang/kernels/ops/attention/minimax_sparse/prefill/_union_tile_fp8_sm90_kernels.py
@@ -2,14 +2,18 @@
-query-group counts, cache size) are not specialized, nor is the
+query-group counts, widening rows, cache size) are not specialized, nor is the
-request) instead of requests x tiles of the longest extend.
+request) instead of requests x tiles of the longest extend. The TMA attention reads
+its tile's (request, tile in request) from a map its predecessor wrote instead:
+values reduced across threads put the TMA pipeline's control and shared-memory
diff -- test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py
@@ -1,27 +1,27 @@
```

### PR #55746 - [Perf] multimodal: Take MiniMax-M3 and DeepSeek-V4.1 per-image work off the tokenizer event loop

- 链接: https://github.com/sgl-project/sglang/pull/55746
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/minimax_m3_vl.py`, `test/registered/unit/multimodal/test_minimax_m31_processor.py`；关联提交 `a9475d17cb00`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+484/-106，可读补丁 767 行。

- `test/registered/unit/multimodal/test_minimax_m31_processor.py` modified +279/-10 (289 lines); hunks: -1,6 +1,7; -11,9 +12,11; symbols: setUp, process_and_combine, run_processor, request
- `python/sglang/srt/multimodal/processors/minimax_m3_vl.py` modified +106/-75 (181 lines); hunks: -2,9 +2,11; -201,28 +203,6 @@ def _compute_sampled_frame_indices(; symbols: _compute_sampled_frame_indices, get_video_tensor, sample_video_frames, _resize_images_for_request

```diff
diff -- test/registered/unit/multimodal/test_minimax_m31_processor.py
@@ -1,6 +1,7 @@
+import threading
@@ -11,9 +12,11 @@
+from sglang.srt.multimodal.media_budget import MediaThreadPool
+from sglang.srt.multimodal.processors.executor import MultimodalProcessorExecutor
@@ -88,31 +91,49 @@ def setUp(self):
+        processor._requests_in_flight = 0
diff -- python/sglang/srt/multimodal/processors/minimax_m3_vl.py
@@ -2,9 +2,11 @@
+import asyncio
-from functools import cached_property
+from contextlib import nullcontext
+from functools import cached_property, partial
@@ -201,28 +203,6 @@ def _compute_sampled_frame_indices(
-async def get_video_tensor(
```

### PR #55242 - [Perf] [NVIDIA] minimax-m3: Serve the SM90 FP8-KV sparse prefill on its dense paths

- 链接: https://github.com/sgl-project/sglang/pull/55242
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/minimax_sparse/base.py`, `python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py`, `python/sglang/srt/layers/attention/minimax_sparse_ops/sm90_sparse_attn.py`, `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py` 等 6 个文件；关联提交 `f044fe7574f9`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+749/-157，可读补丁 1184 行。

- `python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py` modified +171/-30 (201 lines); hunks: -4,6 +4,7; -12,13 +13,24; symbols: __init__, _init_platform_extensions, _make_sm90_fp8_prefill_workspace, _resolve_sm90_sparse_attn
- `test/registered/unit/layers/attention/test_minimax_sparse_subpackage.py` modified +144/-42 (186 lines); hunks: -5,7 +5,7; -32,6 +32,52 @@ def _runner(self, quantization=None):; symbols: _runner, _make_backend, test_package_import_keeps_concrete_backends_lazy, test_prefill_layers_share_one_plan_and_one_block_layout
- `python/sglang/srt/layers/attention/minimax_sparse_ops/sm90_sparse_attn.py` added +162/-0 (162 lines); hunks: -0,0 +1,162; symbols: Sm90SparseAttnGate, _first_failure, resolve_sm90_sparse_attn, _num_sms
- `python/sglang/srt/layers/attention/minimax_sparse_ops/minimax_sparse.py` modified +102/-0 (102 lines); hunks: -23,6 +23,11; -62,6 +67,56 @@ def _warn_gluon_fallback(msg: str) -> None:; symbols: _warn_gluon_fallback, _all_unit_scales, _is_fp8_e4m3, _is_bf16
- `python/sglang/srt/layers/attention/minimax_sparse/base.py` modified +5/-5 (10 lines); hunks: -81,11 +81,11 @@ def __init__(self, runner: ModelRunner):; symbols: __init__
- `test/registered/kernels/ops/attention/test_minimax_sm90_sparse_attn.py` modified +165/-80 (245 lines); hunks: -19,16 +19,16; -177,49 +177,23 @@ def _num_sms():; symbols: _num_sms, _scratch, _fp8_prefill, _fused

```diff
diff -- python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py
@@ -4,6 +4,7 @@
+import time
@@ -12,13 +13,24 @@
+from sglang.srt.layers.attention.minimax_sparse_ops.sm90_sparse_attn import (
+    Sm90Fp8PrefillWorkspace,
+    Sm90SparseAttnGate,
+    resolve_sm90_sparse_attn,
diff -- test/registered/unit/layers/attention/test_minimax_sparse_subpackage.py
@@ -5,7 +5,7 @@
-from unittest.mock import patch
+from unittest.mock import MagicMock, patch
@@ -32,6 +32,52 @@ def _runner(self, quantization=None):
+    def _make_backend(self, pool_cls, backend_cls):
+        hf_config = SimpleNamespace(
+            text_config=None,
diff -- python/sglang/srt/layers/attention/minimax_sparse_ops/sm90_sparse_attn.py
@@ -0,0 +1,162 @@
```

### PR #60346 - [Doc] cookbook: Add v1.0.1 single-node NVIDIA BF16 scaling recipes for Wan2.2 and MiniMax-H3

- 链接: https://github.com/sgl-project/sglang/pull/60346
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx`；关联提交 `68d35e16db26`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+280/-64，可读补丁 531 行。

- `docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx` modified +20/-5 (25 lines); hunks: -186,6 +186,7 @@ return {; -205,6 +206,7 @@ return {

```diff
diff -- docs/src/snippets/configs/MiniMaxAI/minimax-h3.jsx
@@ -186,6 +186,7 @@ return {
+    "a100",
@@ -205,6 +206,7 @@ return {
+    { id: "a100", label: "A100", vram: "80GB", vendor: "ampere" },
@@ -622,15 +624,25 @@ return {
+        { id: "b200-resident-2", hw: "b200", nodes: 1, gpus_per_node: 2, placement: "resident", tp_size: 1, ulysses_degree: 2, ring_degree: 1, encoder: "auto", verifiedWhen: (s) =
+        { id: "b200-resident-1", hw: "b200", nodes: 1, gpus_per_node: 1, placement: "resident", tp_size: 1, ulysses_degree: 1, ring_degree: 1, encoder: "auto", verifiedWhen: (s) =
```

### PR #53105 - [Feat] [NPU] diffusion: Enable and optimize MiniMax-H3-Image on Ascend A3

- 链接: https://github.com/sgl-project/sglang/pull/53105
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx`；关联提交 `c23de43b1786`
- 自动提取（不是人工审计）: GitHub files API，25 个文件，+1902/-135，可读补丁 2683 行。

- `docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx` modified +21/-9 (30 lines); hunks: -8,6 +8,7 @@ export const config = (() => {; -23,13 +24,15 @@ export const config = (() => {

```diff
diff -- docs/src/snippets/configs/MiniMaxAI/minimax-h3-image.jsx
@@ -8,6 +8,7 @@ export const config = (() => {
+    ["a3", "Ascend A3", 64, 4],
@@ -23,13 +24,15 @@ export const config = (() => {
+  const isNpu = (hw) => hw === "a3";
+    if (isNpu(hw)) return { tp_size: gpus >= 4 ? 2 : gpus, ulysses_degree: gpus >= 4 ? gpus / 2 : 1, ring_degree: 1, placement: "resident" };
@@ -41,7 +44,7 @@ export const config = (() => {
-      && (["h200", "b300"].includes(hw) ? gpus > 2 : !isAmd(hw) && hw !== "rtxpro6000")).map((gpus) => ({
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
