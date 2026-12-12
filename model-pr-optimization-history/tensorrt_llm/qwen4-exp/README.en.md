# TensorRT-LLM Qwen4-Exp (Qwen3.8-Flash-Next) Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tensorrt_llm/_torch/configs/qwen4_exp.py` | [#18585](https://github.com/NVIDIA/TensorRT-LLM/pull/18585), [#23476](https://github.com/NVIDIA/TensorRT-LLM/pull/23476) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/archs.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23694](https://github.com/NVIDIA/TensorRT-LLM/pull/23694) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/CMakeLists.txt` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/kernels/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/kernels/moe/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/kernels/moe/blockscaled_contiguous_grouped_gemm_finalize_fusion.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/fused_sigmoid_mul_inplace.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/gelu_erf.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/gelu_tanh.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/silu_and_mul_rows.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_canonical_selection.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_expand_block_indices.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_mtp_reuse_topk.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_nvfp4_pages_to_bf16.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_nvfp4_verify_ptx.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_store.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_kv_store.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_kv_store_nvfp4.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_decode.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_nvfp4.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_nvfp4_decode.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_nvfp4_verify.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_prefill_compress.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_rollback_planes.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_rowtile_attention_cute.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_sparse_gqa_rowtile.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_topk_expand_decode.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_topk_select.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qwen4_exp_attn_decode_prologue.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qwen4_exp_qk_norm_rope.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/spec_rollback_commit.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/verify_step_setup.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/embedding/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/embedding/ngram_hash.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/gemm/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/gemm/bf16_gemv_pdl.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/gemm/fp8_gemv.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/gemm/fp8_per_tensor_mm.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/gemm/low_m_bf16_mm.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/gemm/mid_rows_mm.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/gemm/nvfp4_gemv.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_gated_residual.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_decode_first_cute.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_decode_mix_fp4_cute.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_decode_rows_tc.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_first_rescale_tc.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_inject_norm.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_inject_rstd.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_lowrank_act.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_up_gate_mean.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_up_gate_mean_rstd.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_post_inject.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/jit_variants.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/cute_dsl_nvfp4_gather_grouped_gemm_act_fusion.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/cute_dsl_nvfp4_grouped_gemm.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_block_scale_moe_renorm_permuted.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_block_scale_moe_renorm_routed.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py` | [#23694](https://github.com/NVIDIA/TensorRT-LLM/pull/23694) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp8_block_scale_moe_runner.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fused_sigmoid_gate_mul_add.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/moe_sort.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/moe_unpermute_inplace.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/renorm_moe_routing_op.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/norm/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/norm/flashinfer_gemma_rmsnorm.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/norm/layer_norm.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/norm/rms_norm_gated_token_major.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ngram_token_history.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_gate_conv_inject_norm.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_ngram_embed.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| ... | 235 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8) on 2026-12-12
- Git-traced PRs: 17
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 17
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-09-04 | [#18585](https://github.com/NVIDIA/TensorRT-LLM/pull/18585) | merged | [None][feat] add Qwen3.8-Flash-Next support | `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py`, `tensorrt_llm/_torch/configs/qwen4_exp.py` |
| 2026-09-09 | [#18823](https://github.com/NVIDIA/TensorRT-LLM/pull/18823) | merged | [TRTLLM-16182][fix] load the mixed-precision Qwen3.8-Flash-Next NVFP4 checkpoint | `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` |
| 2026-09-10 | [#18883](https://github.com/NVIDIA/TensorRT-LLM/pull/18883) | merged | [None][perf] fuse decode kernel seams for Qwen3.8-Flash-Next and de-vendor the low-M GEMMs | `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py`, `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py` |
| 2026-09-15 | [#18921](https://github.com/NVIDIA/TensorRT-LLM/pull/18921) | merged | [None][feat] support disaggregated serving for Qwen3.8-Flash-Next | `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`, `tensorrt_llm/_torch/disaggregation/resource/kv_extractor.py`, `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` |
| 2026-10-28 | [#21015](https://github.com/NVIDIA/TensorRT-LLM/pull/21015) | merged | [None][test] Add coverage for Qwen4ExpForConditionalGeneration | `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` |
| 2026-11-10 | [#21841](https://github.com/NVIDIA/TensorRT-LLM/pull/21841) | merged | [None][perf] Reduce Qwen4-Exp PLE padding and workspace | `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`, `tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py`, `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` |
| 2026-11-11 | [#22085](https://github.com/NVIDIA/TensorRT-LLM/pull/22085) | merged | [None][fix] Move two Qwen4 unit tests under ops/ and read YAML QA lists in the Modeling V2 CI selection check | `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py` |
| 2026-11-12 | [#21346](https://github.com/NVIDIA/TensorRT-LLM/pull/21346) | merged | [None][fix] Qwen3.8-Flash-Next: mask FP8 PLE rows by bytes under attention DP | `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`, `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` |
| 2026-11-17 | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621) | merged | [None][feat] Qwen3.8-Flash-Next FP8 modeling_v2: one target for TP1/TP2/TEP2/DEP2/TP4/TEP4/DEP4 on GB300 | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_gate_conv_inject_norm.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py` |
| 2026-11-19 | [#22517](https://github.com/NVIDIA/TensorRT-LLM/pull/22517) | merged | [None][feat] modeling_v2 qwen4_exp: store the PLE host table once per host by default | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` |
| 2026-11-20 | [#22632](https://github.com/NVIDIA/TensorRT-LLM/pull/22632) | merged | [None][fix] modeling_v2 qwen4_exp: release a node PLE host table when it is collected | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` |
| 2026-11-24 | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) | merged | [None][feat] Qwen3.8-Flash-Next modeling_v2: serve sm_107; NVFP4 tp2/tep2, MTP at dep2, dep8 across nodes | `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/ssm/gdn_cached_replay_cute__verify.py` |
| 2026-12-07 | [#23386](https://github.com/NVIDIA/TensorRT-LLM/pull/23386) | merged | [None][fix] Charge the QSA index-K and position pages in the Qwen4-Exp KV cost estimate | `tensorrt_llm/_torch/modules/qwen4_exp/cache_manager.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` |
| 2026-12-09 | [#22994](https://github.com/NVIDIA/TensorRT-LLM/pull/22994) | merged | [None][fix] Qwen3.8-Flash-Next NVFP4 hc first decode kernel: no peer shared-memory load in flight at the cluster exit | `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py` |
| 2026-12-09 | [#23476](https://github.com/NVIDIA/TensorRT-LLM/pull/23476) | merged | [None][feat] Add Qwen4-35B-A3B model support and RTX PRO 6000 recipes | `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/configs/qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` |
| 2026-12-11 | [#23620](https://github.com/NVIDIA/TensorRT-LLM/pull/23620) | merged | [None][fix] Preserve Qwen4 structured content parts and native token-ID multimodal expansion | `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` |
| 2026-12-12 | [#23694](https://github.com/NVIDIA/TensorRT-LLM/pull/23694) | merged | [None][perf] Enable Rubin CuTe DSL MoE for Qwen3.8 Flash Next | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` |

## Per-PR Diff Audit Cards

### PR #18585 - [None][feat] add Qwen3.8-Flash-Next support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18585
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/qwen4_exp.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/modules/qwen4_exp/__init__.py`, `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection.py` and 13 files; associated commits `02746c52d0b1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +14598/-43, 15436 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` added +1291/-0 (1291 lines); hunks: -0,0 +1,1291; symbols: _qwen4_exp_tp_output_reduction_enabled, _validate_qwen4_exp_runtime_config, Qwen4ExpGatedDeltaNet, _postprocess_gdn_output, touching `_qwen4_exp_tp_output_reduction_enabled, _validate_qwen4_exp_runtime_config, Qwen4ExpGatedDeltaNet`; `tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py` added +650/-0 (650 lines); hunks: -0,0 +1,650; symbols: _rank_block, _normalize_moe_module_weights, Qwen4ExpHfWeightMapper, should_skip_module, touching `_rank_block, _normalize_moe_module_weights, Qwen4ExpHfWeightMapper`; `tensorrt_llm/_torch/configs/qwen4_exp.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: _flatten_qwen4_exp_rope, _normalize_qwen4_exp_layer_types, Qwen4ExpTextConfig, __init__, touching `_flatten_qwen4_exp_rope, _normalize_qwen4_exp_layer_types, Qwen4ExpTextConfig`; `tensorrt_llm/_torch/configs/__init__.py` modified +11/-0 (11 lines); hunks: -27,6 +27,11; -73,6 +78,9 @@ def _register_custom_configs_with_transformers() -> None:; symbols: _register_custom_configs_with_transformers, touching `_register_custom_configs_with_transformers`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` added +1291/-0 (1291 lines); hunks: -0,0 +1,1291; symbols: _qwen4_exp_tp_output_reduction_enabled, _validate_qwen4_exp_runtime_config, Qwen4ExpGatedDeltaNet, _postprocess_gdn_output
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py` added +650/-0 (650 lines); hunks: -0,0 +1,650; symbols: _rank_block, _normalize_moe_module_weights, Qwen4ExpHfWeightMapper, should_skip_module
  - `tensorrt_llm/_torch/configs/qwen4_exp.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: _flatten_qwen4_exp_rope, _normalize_qwen4_exp_layer_types, Qwen4ExpTextConfig, __init__
  - `tensorrt_llm/_torch/configs/__init__.py` modified +11/-0 (11 lines); hunks: -27,6 +27,11; -73,6 +78,9 @@ def _register_custom_configs_with_transformers() -> None:; symbols: _register_custom_configs_with_transformers
  - `tensorrt_llm/_torch/models/checkpoints/__init__.py` modified +6/-1 (7 lines); hunks: -1,3 +1,6; -16,6 +19,7
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen4_exp.py
@@ -0,0 +1,1291 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py
@@ -0,0 +1,650 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/configs/qwen4_exp.py
@@ -0,0 +1,201 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` added +1291/-0; `tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py` added +650/-0; `tensorrt_llm/_torch/configs/qwen4_exp.py` added +201/-0; `tensorrt_llm/_torch/configs/__init__.py` modified +11/-0; `tensorrt_llm/_torch/models/checkpoints/__init__.py` modified +6/-1; `tensorrt_llm/_torch/models/__init__.py` modified +2/-0
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` added +1384/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/references/mmmu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18823 - [TRTLLM-16182][fix] load the mixed-precision Qwen3.8-Flash-Next NVFP4 checkpoint

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18823
- Status/date: merged / 2026-09-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/modules/qwen4_exp/ple.py`; associated commits `e1e6bcca3b7c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +129/-59, 367 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +2/-1 (3 lines); hunks: -50,7 +50,7; -1119,6 +1119,7 @@ class Qwen4ExpForCausalLM(SpecDecOneEngineForCausalLM[Qwen...; symbols: Qwen4ExpForCausalLM, __init__, touching `Qwen4ExpForCausalLM, __init__`; `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +17/-5 (22 lines); hunks: -28,6 +28,8; -48,6 +50,8; symbols: _uses_ple_host_offload, _uses_scaled_fp8_ngram_table, _first_eos_token_id, touching `_uses_ple_host_offload, _uses_scaled_fp8_ngram_table, _first_eos_token_id`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +2/-1 (3 lines); hunks: -50,7 +50,7; -1119,6 +1119,7 @@ class Qwen4ExpForCausalLM(SpecDecOneEngineForCausalLM[Qwen...; symbols: Qwen4ExpForCausalLM, __init__
  - `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +17/-5 (22 lines); hunks: -28,6 +28,8; -48,6 +50,8; symbols: _uses_ple_host_offload, _uses_scaled_fp8_ngram_table, _first_eos_token_id
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen4_exp.py
@@ -50,7 +50,7 @@
-from .modeling_qwen3_5 import _normalize_qwen35_exclude_modules
+from .modeling_qwen3_5 import _normalize_qwen35_exclude_modules, _normalize_qwen35_quant_config_dict
@@ -1119,6 +1119,7 @@ class Qwen4ExpForCausalLM(SpecDecOneEngineForCausalLM[Qwen4ExpModel, PretrainedC
+        _normalize_qwen35_quant_config_dict(model_config)
diff -- tensorrt_llm/_torch/modules/qwen4_exp/ple.py
@@ -28,6 +28,8 @@
+from tensorrt_llm.quantization.mode import QuantAlgo
+from tensorrt_llm.quantization.modelopt_config import canonicalize_quant_algo
@@ -48,6 +50,8 @@
+# Substring both quantization schemas use to name the PLE n-gram table.
+_NGRAM_TABLE_MARKER = "ple.ple_embedding.ngram_embedding"
@@ -65,13 +69,21 @@ def _uses_scaled_fp8_ngram_table(config: object) -> bool:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +2/-1; `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +17/-5
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/references/mmmu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18883 - [None][perf] fuse decode kernel seams for Qwen3.8-Flash-Next and de-vendor the low-M GEMMs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18883
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection.py`, `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`, `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py`; associated commits `f5fabd47d554`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +878/-1538, 2953 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +29/-9 (38 lines); hunks: -15,7 +15,7; -51,7 +51,7; symbols: _qwen4_exp_tp_output_reduction_enabled, forward, skip_forward, touching `_qwen4_exp_tp_output_reduction_enabled, forward, skip_forward`; `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py` modified +188/-1 (189 lines); hunks: -446,4 +446,191 @@ def _(; symbols: _, _hc_moe_finalize_combine_norm_kernel, hc_moe_finalize_combine_norm, touching `_, _hc_moe_finalize_combine_norm_kernel, hc_moe_finalize_combine_norm`; `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py` modified +127/-1 (128 lines); hunks: -6,7 +6,17; -298,3 +308,119 @@ def test_combine_norm_rejects_a_reshaped_norm_weight():; symbols: _reference_mix, test_combine_norm_rejects_a_reshaped_norm_weight, test_deferred_moe_finalize_matches_staged_combine_norm_and_graph, touching `_reference_mix, test_combine_norm_rejects_a_reshaped_norm_weight, test_deferred_moe_finalize_matches_staged_combine_norm_and_graph`; `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +102/-0 (102 lines); hunks: -377,6 +377,108 @@ def test_text_model_is_eligible_for_online_eplb() -> None:; symbols: test_text_model_is_eligible_for_online_eplb, test_shared_expert_finalize_defers_only_when_no_collective_follows, finalize, _AllReduce, touching `test_text_model_is_eligible_for_online_eplb, test_shared_expert_finalize_defers_only_when_no_collective_follows, finalize`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +29/-9 (38 lines); hunks: -15,7 +15,7; -51,7 +51,7; symbols: _qwen4_exp_tp_output_reduction_enabled, forward, skip_forward
  - `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py` modified +188/-1 (189 lines); hunks: -446,4 +446,191 @@ def _(; symbols: _, _hc_moe_finalize_combine_norm_kernel, hc_moe_finalize_combine_norm
  - `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py` modified +127/-1 (128 lines); hunks: -6,7 +6,17; -298,3 +308,119 @@ def test_combine_norm_rejects_a_reshaped_norm_weight():; symbols: _reference_mix, test_combine_norm_rejects_a_reshaped_norm_weight, test_deferred_moe_finalize_matches_staged_combine_norm_and_graph
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +102/-0 (102 lines); hunks: -377,6 +377,108 @@ def test_text_model_is_eligible_for_online_eplb() -> None:; symbols: test_text_model_is_eligible_for_online_eplb, test_shared_expert_finalize_defers_only_when_no_collective_follows, finalize, _AllReduce
  - `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection.py` modified +78/-1 (79 lines); hunks: -12,12 +12,23; -393,6 +404,72 @@ def combine_and_mix(; symbols: GroupedRMSNorm, combine_and_mix, can_fuse_deferred_moe, combine_deferred_moe_and_mix
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen4_exp.py
@@ -15,7 +15,7 @@
-from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Tuple
+from typing import TYPE_CHECKING, Dict, List, Literal, Optional
@@ -51,7 +51,7 @@
-from .modeling_qwen3_next import Qwen3NextSparseMoeBlock
+from .modeling_qwen3_next import Qwen3NextSparseMoeBlock, _DeferredSharedExpertFinalize
@@ -66,6 +66,9 @@
diff -- tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py
@@ -446,4 +446,191 @@ def _(
-__all__ = ["hc_combine", "hc_combine_norm", "hc_gate_mix", "hc_silu"]
+@triton.jit
+def _hc_moe_finalize_combine_norm_kernel(
+    residual_ptr,
+    routed_ptr,
+    shared_ptr,
diff -- tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py
@@ -6,7 +6,17 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +29/-9; `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py` modified +188/-1; `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection.py` modified +78/-1
  - tests: `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py` modified +127/-1; `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +102/-0
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/attention/sparse/qsa/test_qsa_sparse.py`, `tests/unittest/_torch/modeling/test_qsa_runtime_wiring.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`, `tests/unittest/_torch/modules/test_low_m_gemm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18921 - [None][feat] support disaggregated serving for Qwen3.8-Flash-Next

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18921
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`; associated commits `64fbd92b1071`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +1840/-404, 3190 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +23/-5 (28 lines); hunks: -532,13 +532,26 @@ def test_ple_cache_layout_excludes_separate_mtp_draft() ->...; -547,7 +560,13 @@ def test_v2_cache_estimator_counts_ple_lifecycle_state() ->...; symbols: test_ple_cache_layout_excludes_separate_mtp_draft, test_v2_cache_estimator_counts_ple_lifecycle_state, touching `test_ple_cache_layout_excludes_separate_mtp_draft, test_v2_cache_estimator_counts_ple_lifecycle_state`; `tensorrt_llm/_torch/disaggregation/resource/kv_extractor.py` modified +202/-212 (414 lines); hunks: -14,10 +14,9; -30,6 +29,7; symbols: KVRegionExtractorV1, __init__, _slot_layout, page_table, touching `KVRegionExtractorV1, __init__, _slot_layout`; `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +135/-73 (208 lines); hunks: -28,6 +28,11; -343,9 +348,18 @@ class MambaPolicy:; symbols: MambaPolicy, __init__, should_send, build_mapper, touching `MambaPolicy, __init__, should_send`; `tensorrt_llm/_torch/disaggregation/resource/page.py` modified +66/-20 (86 lines); hunks: -17,14 +17,16; -64,9 +66,11 @@ class MapperKind(IntEnum):; symbols: MapperKind, RoleLayout, PhysicalPool, PoolView, touching `MapperKind, RoleLayout, PhysicalPool`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +23/-5 (28 lines); hunks: -532,13 +532,26 @@ def test_ple_cache_layout_excludes_separate_mtp_draft() ->...; -547,7 +560,13 @@ def test_v2_cache_estimator_counts_ple_lifecycle_state() ->...; symbols: test_ple_cache_layout_excludes_separate_mtp_draft, test_v2_cache_estimator_counts_ple_lifecycle_state
  - `tensorrt_llm/_torch/disaggregation/resource/kv_extractor.py` modified +202/-212 (414 lines); hunks: -14,10 +14,9; -30,6 +29,7; symbols: KVRegionExtractorV1, __init__, _slot_layout, page_table
  - `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +135/-73 (208 lines); hunks: -28,6 +28,11; -343,9 +348,18 @@ class MambaPolicy:; symbols: MambaPolicy, __init__, should_send, build_mapper
  - `tensorrt_llm/_torch/disaggregation/resource/page.py` modified +66/-20 (86 lines); hunks: -17,14 +17,16; -64,9 +66,11 @@ class MapperKind(IntEnum):; symbols: MapperKind, RoleLayout, PhysicalPool, PoolView
  - `tensorrt_llm/_torch/disaggregation/resource/utils.py` modified +46/-1 (47 lines); hunks: -15,14 +15,15; -156,6 +157,50 @@ def get_global_layer_ids(layer_group: AttentionLayerGroup)...; symbols: get_global_layer_ids, get_hosted_global_layer_ids, get_replicated_role_layers, find_replicated_role_mismatch
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_qwen4_exp_support.py
@@ -532,13 +532,26 @@ def test_ple_cache_layout_excludes_separate_mtp_draft() -> None:
-def test_v2_cache_estimator_counts_ple_lifecycle_state() -> None:
+@pytest.mark.parametrize(
+    "offsets_from_start,offsets_from_end,expected_state_slots",
+    [
+        # Two live request slots plus one non-speculative CUDA-graph dummy slot.
+        ([], [], 3),
diff -- tensorrt_llm/_torch/disaggregation/resource/kv_extractor.py
@@ -14,10 +14,9 @@
-from typing import Dict, List, Optional, Sequence
+from typing import Dict, List, Optional, Tuple
-import torch
@@ -30,6 +29,7 @@
+    CacheKind,
@@ -38,9 +38,11 @@
diff -- tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py
@@ -28,6 +28,11 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +23/-5
  - runtime: `tensorrt_llm/_torch/disaggregation/resource/kv_extractor.py` modified +202/-212; `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +135/-73; `tensorrt_llm/_torch/disaggregation/resource/page.py` modified +66/-20; `tensorrt_llm/_torch/disaggregation/resource/utils.py` modified +46/-1; `tensorrt_llm/_torch/disaggregation/native/peer.py` modified +20/-21; `tensorrt_llm/_torch/pyexecutor/kv_cache/mamba_cache_manager.py` modified +39/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_disaggregated_serving.py`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`, `tests/integration/test_lists/test-db/l0_gb300.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21015 - [None][test] Add coverage for Qwen4ExpForConditionalGeneration

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21015
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`; associated commits `186d7f4a71b0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +130/-0, 137 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +130/-0 (130 lines); hunks: -228,6 +228,136 @@ def test_text_model_registration_and_defaults() -> None:; symbols: test_text_model_registration_and_defaults, test_conditional_generation_text_forward, prepare_metadata, test_empty_architecture_list_is_not_qwen4_exp, touching `test_text_model_registration_and_defaults, test_conditional_generation_text_forward, prepare_metadata`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +130/-0 (130 lines); hunks: -228,6 +228,136 @@ def test_text_model_registration_and_defaults() -> None:; symbols: test_text_model_registration_and_defaults, test_conditional_generation_text_forward, prepare_metadata, test_empty_architecture_list_is_not_qwen4_exp
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_qwen4_exp_support.py
@@ -228,6 +228,136 @@ def test_text_model_registration_and_defaults() -> None:
+@pytest.mark.skipif(
+    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
+    reason="requires CUDA with bfloat16 support",
+)
+@torch.inference_mode()
+def test_conditional_generation_text_forward() -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +130/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21841 - [None][perf] Reduce Qwen4-Exp PLE padding and workspace

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21841
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modules/qwen4_exp/ple.py`, `tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py`, `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`, `tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py`; associated commits `15f734453633`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +618/-26, 818 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +257/-4 (261 lines); hunks: -33,6 +33,9; -704,9 +707,259 @@ def record_conv1d(input_tensor, *args, **kwargs):; symbols: record_conv1d, test_ple_attention_dp_row_shard_preserves_local_token_order, test_ple_uniform_layout_with_contexts_matches_joint_short_conv, test_ple_mixed_speculative_workspace_and_rollback, touching `record_conv1d, test_ple_attention_dp_row_shard_preserves_local_token_order, test_ple_uniform_layout_with_contexts_matches_joint_short_conv`; `tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py` modified +231/-1 (232 lines); hunks: -2,7 +2,7; -486,13 +486,243 @@ def _(; symbols: _, _packed_short_conv_kernel, _packed_short_conv_state_kernel, can_use_ple_packed_short_conv, touching `_, _packed_short_conv_kernel, _packed_short_conv_state_kernel`; `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +57/-20 (77 lines); hunks: -36,10 +36,12; -174,6 +176,8 @@ class PLEMetadata:; symbols: PLEMetadata, build, touching `PLEMetadata, build`; `tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py` modified +73/-1 (74 lines); hunks: -1,6 +1,6; -10,10 +10,12; symbols: test_ple_decode_kernels_replay_in_cuda_graph, _packed_layout, test_ple_packed_short_conv_matches_per_request_conv, test_ple_packed_short_conv_rejects_unsupported_inputs, touching `test_ple_decode_kernels_replay_in_cuda_graph, _packed_layout, test_ple_packed_short_conv_matches_per_request_conv`.
- Code diff details:
  - `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +257/-4 (261 lines); hunks: -33,6 +33,9; -704,9 +707,259 @@ def record_conv1d(input_tensor, *args, **kwargs):; symbols: record_conv1d, test_ple_attention_dp_row_shard_preserves_local_token_order, test_ple_uniform_layout_with_contexts_matches_joint_short_conv, test_ple_mixed_speculative_workspace_and_rollback
  - `tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py` modified +231/-1 (232 lines); hunks: -2,7 +2,7; -486,13 +486,243 @@ def _(; symbols: _, _packed_short_conv_kernel, _packed_short_conv_state_kernel, can_use_ple_packed_short_conv
  - `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +57/-20 (77 lines); hunks: -36,10 +36,12; -174,6 +176,8 @@ class PLEMetadata:; symbols: PLEMetadata, build
  - `tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py` modified +73/-1 (74 lines); hunks: -1,6 +1,6; -10,10 +10,12; symbols: test_ple_decode_kernels_replay_in_cuda_graph, _packed_layout, test_ple_packed_short_conv_matches_per_request_conv, test_ple_packed_short_conv_rejects_unsupported_inputs
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modules/test_qwen4_exp_ple.py
@@ -33,6 +33,9 @@
+from tensorrt_llm._torch.configs.qwen4_exp import Qwen4ExpTextConfig
+from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpModel
+from tensorrt_llm._torch.modules.qwen4_exp import ple as ple_module
@@ -704,9 +707,259 @@ def record_conv1d(input_tensor, *args, **kwargs):
-def test_ple_attention_dp_row_shard_preserves_local_token_order(monkeypatch) -> None:
-    from tensorrt_llm._torch.modules.qwen4_exp import ple as qwen4_exp_ple
diff -- tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py
@@ -2,7 +2,7 @@
-"""Shape-specialized fused kernels for decode-sized Qwen4-Exp PLE.
+"""Shape-specialized fused kernels for Qwen4-Exp PLE decode and packed context chunks.
@@ -486,13 +486,243 @@ def _(
+@triton.jit
+def _packed_short_conv_kernel(
+    value_ptr,
diff -- tensorrt_llm/_torch/modules/qwen4_exp/ple.py
@@ -36,10 +36,12 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +257/-4; `tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py` modified +73/-1
  - runtime: `tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py` modified +231/-1; `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +57/-20
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`, `tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22085 - [None][fix] Move two Qwen4 unit tests under ops/ and read YAML QA lists in the Modeling V2 CI selection check

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22085
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py`; associated commits `672e049cc99a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +12/-1, 25 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py` renamed +0/-0 (0 lines); `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py` renamed +0/-0 (0 lines).
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py` renamed +0/-0 (0 lines)
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py` renamed +0/-0 (0 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py` renamed +0/-0; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py` renamed +0/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21346 - [None][fix] Qwen3.8-Flash-Next: mask FP8 PLE rows by bytes under attention DP

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21346
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modules/qwen4_exp/ple.py`, `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`; associated commits `ad43776e8f65`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +118/-25, 204 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +82/-0 (82 lines); hunks: -1018,3 +1018,85 @@ def fake_reducescatter(partial, actual_mapping, dim, sizes):; symbols: fake_reducescatter, test_ple_attention_dp_row_shard_masks_fp8_table, fake_allgather, touching `fake_reducescatter, test_ple_attention_dp_row_shard_masks_fp8_table, fake_allgather`; `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +7/-1 (8 lines); hunks: -942,7 +942,13 @@ def embed(; symbols: embed, touching `embed`.
- Code diff details:
  - `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +82/-0 (82 lines); hunks: -1018,3 +1018,85 @@ def fake_reducescatter(partial, actual_mapping, dim, sizes):; symbols: fake_reducescatter, test_ple_attention_dp_row_shard_masks_fp8_table, fake_allgather
  - `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +7/-1 (8 lines); hunks: -942,7 +942,13 @@ def embed(; symbols: embed
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modules/test_qwen4_exp_ple.py
@@ -1018,3 +1018,85 @@ def fake_reducescatter(partial, actual_mapping, dim, sizes):
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 masking is checked on CUDA")
+def test_ple_attention_dp_row_shard_masks_fp8_table(monkeypatch: pytest.MonkeyPatch) -> None:
+    from tensorrt_llm._torch.modules.qwen4_exp import ple as qwen4_exp_ple
+    # Host offload would build a BF16 pinned table instead of the resident one under test.
+    monkeypatch.setenv("TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD", "0")
+    config = _make_config()
diff -- tensorrt_llm/_torch/modules/qwen4_exp/ple.py
@@ -942,7 +942,13 @@ def embed(
-        partial.masked_fill_(~owned.unsqueeze(-1), 0)
+        # FP8 rows stay quantized until _finish_embedding_lookup, and FP8 has no
+        # masked_fill_ kernel. An all-zero byte is +0.0 in both FP8 formats, so
+        # clearing the raw bytes matches masking after dequantization.
+        if partial.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
+            partial.view(torch.uint8).masked_fill_(~owned.unsqueeze(-1), 0)
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +82/-0
  - runtime: `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +7/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21621 - [None][feat] Qwen3.8-Flash-Next FP8 modeling_v2: one target for TP1/TP2/TEP2/DEP2/TP4/TEP4/DEP4 on GB300

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21621
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/fused_sigmoid_mul_inplace.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_nvfp4.py` and 33 files; associated commits `5007a5be99e8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 129 files, +39967/-198, 29135 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: host_table_mode, _warn_fallback, chunk_rows, chunk_range, touching `host_table_mode, _warn_fallback, chunk_rows`; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_gate_conv_inject_norm.py` modified +232/-42 (274 lines); hunks: -31,6 +31,11; -39,6 +44,7; symbols: _rms, _injected_stream, _ple_gate_kernel, touching `_rms, _injected_stream, _ple_gate_kernel`; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py` modified +196/-16 (212 lines); hunks: -11,10 +11,13; -31,6 +34,10; symbols: _qsa_index_scores_visible_split_kernel, _qsa_index_scores_visible_split, touching `_qsa_index_scores_visible_split_kernel, _qsa_index_scores_visible_split`; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py` added +175/-0 (175 lines); hunks: -0,0 +1,175; symbols: socket_name, _peer_uid, OwnedSegment, __init__, touching `socket_name, _peer_uid, OwnedSegment`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: host_table_mode, _warn_fallback, chunk_rows, chunk_range
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_gate_conv_inject_norm.py` modified +232/-42 (274 lines); hunks: -31,6 +31,11; -39,6 +44,7; symbols: _rms, _injected_stream, _ple_gate_kernel
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py` modified +196/-16 (212 lines); hunks: -11,10 +11,13; -31,6 +34,10; symbols: _qsa_index_scores_visible_split_kernel, _qsa_index_scores_visible_split
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py` added +175/-0 (175 lines); hunks: -0,0 +1,175; symbols: socket_name, _peer_uid, OwnedSegment, __init__
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_up_gate_mean.py` modified +112/-23 (135 lines); hunks: -195,11 +195,22 @@ class HcUpGateMeanKernel:; -211,6 +222,12 @@ def __init__(; symbols: HcUpGateMeanKernel, __init__, _setup, SharedStorage
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py
@@ -0,0 +1,577 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Where the PLE n-gram table lives in host memory, for both Qwen3.8-Flash-Next targets.
+The table's rows are cut into `CHUNKS` fixed chunks (`chunk_rows`); a rank of a server of
+`world` ranks is responsible for chunks `[rank * CHUNKS / world, (rank + 1) * CHUNKS / world)`.
+`PLE_HOST_TABLE_ENV` picks how the rows are stored and looked up:
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_gate_conv_inject_norm.py
@@ -31,6 +31,11 @@
+from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.jit_variants import (
+    compile_only,
+    first_time,
+    mark_warmed,
+)
@@ -39,6 +44,7 @@
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py
@@ -11,10 +11,13 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` added +577/-0; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_gate_conv_inject_norm.py` modified +232/-42; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py` modified +196/-16; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py` added +175/-0; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_up_gate_mean.py` modified +112/-23; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_topk_expand_decode.py` modified +74/-16
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/norm/test_modeling_v2_qwen4_exp_rms_norm_gated_token_major.py` modified +92/-5; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/ple/test_modeling_v2_ple_gate_conv_inject_norm.py` modified +87/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/norm/test_modeling_v2_qwen4_exp_rms_norm_gated_token_major.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/ple/test_modeling_v2_ple_gate_conv_inject_norm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22517 - [None][feat] modeling_v2 qwen4_exp: store the PLE host table once per host by default

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22517
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py`; associated commits `6029a0d82298`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +7/-5, 44 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +6/-5 (11 lines); hunks: -6,13 +6,14; -41,7 +42,7; symbols: host_table_mode, touching `host_table_mode`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +6/-5 (11 lines); hunks: -6,13 +6,14; -41,7 +42,7; symbols: host_table_mode
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py
@@ -6,13 +6,14 @@
-* `rank` (default): every rank holds the whole table in private host memory.
+* `rank`: every rank holds the whole table in private host memory.
-* `node`: every chunk is one CUDA VMM allocation on host NUMA memory, shared by every process of
-  the host through `chunk_broker`; every rank maps all chunks back to back and gathers locally.
+* `node` (default): every chunk is one CUDA VMM allocation on host NUMA memory, shared by every
+  process of the host through `chunk_broker`; every rank maps all chunks back to back and gathers
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +6/-5
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22632 - [None][fix] modeling_v2 qwen4_exp: release a node PLE host table when it is collected

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22632
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py`; associated commits `a4e0134a94ab`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +53/-31, 203 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +41/-26 (67 lines); hunks: -30,6 +30,7; -335,6 +336,28 @@ def close(self) -> None:; symbols: close, _NodeShare, __init__, _all_agree, touching `close, _NodeShare, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +41/-26 (67 lines); hunks: -30,6 +30,7; -335,6 +336,28 @@ def close(self) -> None:; symbols: close, _NodeShare, __init__, _all_agree
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py
@@ -30,6 +30,7 @@
+import weakref
@@ -335,6 +336,28 @@ def close(self) -> None:
+class _NodeShare:
+    """This process's part in a `node` table: the chunks it owns and serves (`segments`, whose
+    broker threads run until closed), their exported descriptors (`fds`) and the mapped chunks
+    (`vmm`)."""
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +41/-26
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22552 - [None][feat] Qwen3.8-Flash-Next modeling_v2: serve sm_107; NVFP4 tp2/tep2, MTP at dep2, dep8 across nodes

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22552
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/archs.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/fused_sigmoid_mul_inplace.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/gelu_erf.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/gelu_tanh.py` and 215 files; associated commits `ad10079f11ed`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 231 files, +1460/-870, 6501 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py` renamed +88/-38 (126 lines); hunks: -3,9 +3,10; -17,14 +18,13; symbols: _declined, test_routing_and_the_target_agree_on_the_gpu, test_mtp_at_every_draft_length_routes_at_dep4, test_dep2_declines_speculation, touching `_declined, test_routing_and_the_target_agree_on_the_gpu, test_mtp_at_every_draft_length_routes_at_dep4`; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` renamed +65/-27 (92 lines); hunks: -1,18 +1,19; -174,6 +175,7; symbols: __init__, _build_dense_copies, _tp_sum_op, tp_sum, touching `__init__, _build_dense_copies, _tp_sum_op`; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/ssm/gdn_cached_replay_cute__verify.py` renamed +67/-13 (80 lines); hunks: -3,7 +3,8; -53,15 +54,16; symbols: cached_replay_update, _tep2_cell, _tep4_cell, GdnCachedReplayCute, touching `cached_replay_update, _tep2_cell, _tep4_cell`; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/routing.py` modified +36/-42 (78 lines); hunks: -2,12 +2,12; -18,36 +18,34; symbols: layout, route, for, touching `layout, route, for`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py` renamed +88/-38 (126 lines); hunks: -3,9 +3,10; -17,14 +18,13; symbols: _declined, test_routing_and_the_target_agree_on_the_gpu, test_mtp_at_every_draft_length_routes_at_dep4, test_dep2_declines_speculation
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` renamed +65/-27 (92 lines); hunks: -1,18 +1,19; -174,6 +175,7; symbols: __init__, _build_dense_copies, _tp_sum_op, tp_sum
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/ssm/gdn_cached_replay_cute__verify.py` renamed +67/-13 (80 lines); hunks: -3,7 +3,8; -53,15 +54,16; symbols: cached_replay_update, _tep2_cell, _tep4_cell, GdnCachedReplayCute
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/routing.py` modified +36/-42 (78 lines); hunks: -2,12 +2,12; -18,36 +18,34; symbols: layout, route, for
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp8_block_scale_moe_runner.py` modified +56/-14 (70 lines); hunks: -13,7 +13,8; -64,10 +65,11 @@ def _geom(hidden, inter, num_experts, top_k, offset=0, local...; symbols: _geom, _window, Fp8BlockScaleMoeRunner
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py
@@ -3,9 +3,10 @@
-the attention-DP layouts dep4 (with or without MTP) and dep2 (the disaggregated-serving
-engines' layout, without speculation), neither with a breakable prefill graph. The layouts
-the target does not serve fall back under `auto`. The tp1 engine choices are exercised in
+the attention-DP layouts dep4 and dep2 (the disaggregated-serving engines' layout) with or
+without MTP, neither with a breakable prefill graph, and tp2, tep2
+and dep8 across nodes, on every GPU in `archs.SERVED`. The layouts the target does
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py
@@ -1,18 +1,19 @@
-"""ModelingV2 target: Qwen3.8-Flash-Next-NVFP4 / sm_103 / default.
+"""ModelingV2 target: Qwen3.8-Flash-Next-NVFP4 / sm_10x / default.
-One target for the layouts `routing.py` admits in one node: one rank (tp1, every head and
+One target for the layouts `routing.py` admits: one rank (tp1, every head and
-group. The core holds the static
-structure (this rank's share of the weights, derived operands, per-manager pool views);
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/ssm/gdn_cached_replay_cute__verify.py
@@ -3,7 +3,8 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py` renamed +88/-38; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/test_routing_and_layout.py` renamed +44/-25; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py` renamed +50/-15
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` renamed +65/-27; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/ssm/gdn_cached_replay_cute__verify.py` renamed +67/-13; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/routing.py` modified +36/-42; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp8_block_scale_moe_runner.py` modified +56/-14; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_block_scale_moe_renorm_routed.py` modified +38/-15
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/test_routing_and_layout.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23386 - [None][fix] Charge the QSA index-K and position pages in the Qwen4-Exp KV cost estimate

- Status/date: merged / 2026-12-07T15:03:39Z

Qwen4-Exp allocates QSA index keys and three int32 position coordinates alongside its attention pages. The hybrid cache manager's pre-allocation estimate previously omitted these bytes and could admit a larger cache than the budget allowed. Its override obtains the local attention layer count for the actual target or separate MTP draft. It charges index keys once per local attention layer, position coordinates once per token, and rounds one 16-byte packing step per block up to a per-token allowance.

```python
return slope + side_bytes, intercept, page_bytes
```

A recurrent-only local stage, a different sparse algorithm and a different model retain the inherited estimate. When the base slope is implicit, the override resolves the per-token cost first. For the upstream test with 32 tokens per block, index payload 64 bytes and three int32 coordinates, the target has two local attention layers and the draft has one. Compare the change in the per-token slope against 140 and 76 payload bytes respectively, plus at most one packing byte. The PR reports CPU tests on its final revision and a separate earlier GB300 run. [Full diff, 118 lines across two files, +84/−1](https://github.com/NVIDIA/TensorRT-LLM/pull/23386/files) · [Estimator and allocation](https://github.com/NVIDIA/TensorRT-LLM/blob/a61f5877417d18c0eb4f71e7f85a2fb98b256486/tensorrt_llm/_torch/modules/qwen4_exp/cache_manager.py#L1093-L1133).

### PR #22994 - [None][fix] Qwen3.8-Flash-Next NVFP4 hc first decode kernel: no peer shared-memory load in flight at the cluster exit

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22994
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py`; associated commits `68f6a074d3a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +322/-13, 390 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py` modified +294/-0 (294 lines); hunks: -5,11 +5,15; -93,3 +97,293 @@ def test_cuda_graph_capture_and_replay(rows) -> None:; symbols: test_cuda_graph_capture_and_replay, _callee, _parents, _outer, touching `test_cuda_graph_capture_and_replay, _callee, _parents`; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py` modified +28/-13 (41 lines); hunks: -84,14 +84,16 @@ def _mapa(addr, rank, *, loc=None, ip=None):; -455,8 +457,9 @@ class SharedStorage:; symbols: _mapa, _ld_dsmem_f32, _ld_dsmem_f32_if, SharedStorage, touching `_mapa, _ld_dsmem_f32, _ld_dsmem_f32_if`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py` modified +294/-0 (294 lines); hunks: -5,11 +5,15; -93,3 +97,293 @@ def test_cuda_graph_capture_and_replay(rows) -> None:; symbols: test_cuda_graph_capture_and_replay, _callee, _parents, _outer
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py` modified +28/-13 (41 lines); hunks: -84,14 +84,16 @@ def _mapa(addr, rank, *, loc=None, ip=None):; -455,8 +457,9 @@ class SharedStorage:; symbols: _mapa, _ld_dsmem_f32, _ld_dsmem_f32_if, SharedStorage
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py
@@ -5,11 +5,15 @@
+import ast
+from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.ops.hc import (  # noqa: E501
+    qwen4_exp_hc_decode_tc_first__decode as kernel_module,
+)
@@ -93,3 +97,293 @@ def test_cuda_graph_capture_and_replay(rows) -> None:
+_PEER_LOADS = ("_ld_dsmem_f32", "_ld_dsmem_f32_if")
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py
@@ -84,14 +84,16 @@ def _mapa(addr, rank, *, loc=None, ip=None):
-def _ld_dsmem_f32(addr, *, loc=None, ip=None):
-    """`ld.shared::cluster.f32`; volatile so it stays behind the cluster barrier."""
+def _ld_dsmem_f32_if(addr, pred, *, loc=None, ip=None):
+    """`ld.shared::cluster.f32` where `pred` is not 0, else 0.0 with nothing read; volatile
+    so it stays behind the cluster barrier."""
-            [cutlass.Int32(addr)],
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py` modified +294/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py` modified +28/-13
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23476 - [None][feat] Add Qwen4-35B-A3B model support and RTX PRO 6000 recipes

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23476
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/qwen4_exp.py`, `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`; associated commits `8629ecdf7d6b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +268/-20, 451 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +70/-1 (71 lines); hunks: -1284,13 +1284,82 @@ def load_weights(; symbols: load_weights, _processor_process_images, _processor_process_videos, _add_processor_mixin_helpers, touching `load_weights, _processor_process_images, _processor_process_videos`; `tensorrt_llm/_torch/configs/qwen4_exp.py` modified +3/-5 (8 lines); hunks: -115,6 +115,7 @@ def __init__(self, **kwargs: object) -> None:; -154,6 +155,7 @@ def __init__(; symbols: __init__, is, touching `__init__, is`; `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +62/-0 (62 lines); hunks: -159,6 +159,68 @@ def test_composite_config_preserves_vision_without_remote_c...; symbols: test_composite_config_preserves_vision_without_remote_code, test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_fp8_config_preserves_mtp_exclusions, touching `test_composite_config_preserves_vision_without_remote_code, test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +70/-1 (71 lines); hunks: -1284,13 +1284,82 @@ def load_weights(; symbols: load_weights, _processor_process_images, _processor_process_videos, _add_processor_mixin_helpers
  - `tensorrt_llm/_torch/configs/qwen4_exp.py` modified +3/-5 (8 lines); hunks: -115,6 +115,7 @@ def __init__(self, **kwargs: object) -> None:; -154,6 +155,7 @@ def __init__(; symbols: __init__, is
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +62/-0 (62 lines); hunks: -159,6 +159,68 @@ def test_composite_config_preserves_vision_without_remote_c...; symbols: test_composite_config_preserves_vision_without_remote_code, test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_fp8_config_preserves_mtp_exclusions
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen4_exp.py
@@ -1284,13 +1284,82 @@ def load_weights(
+def _processor_process_images(self: Any, images: Any, **kwargs: Any):
+    """Fallback for transformers 5.8 ``ProcessorMixin._process_images``."""
+    from transformers.image_utils import make_flat_list_of_images
+    processed = self.image_processor(images, **kwargs)
+    replacements = (
+        [
diff -- tensorrt_llm/_torch/configs/qwen4_exp.py
@@ -115,6 +115,7 @@ def __init__(self, **kwargs: object) -> None:
+        kwargs.pop("model_type", None)
@@ -154,6 +155,7 @@ def __init__(
+        kwargs.pop("model_type", None)
@@ -183,11 +185,6 @@ def __init__(
-            # Early checkpoints used the composite model type for this nested
-            # block. The runtime class is unambiguous once it is nested here.
diff -- tests/unittest/_torch/modeling/test_qwen4_exp_support.py
@@ -159,6 +159,68 @@ def test_composite_config_preserves_vision_without_remote_code(tmp_path) -> None
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +70/-1; `tensorrt_llm/_torch/configs/qwen4_exp.py` modified +3/-5
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +62/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23620 - [None][fix] Preserve Qwen4 structured content parts and native token-ID multimodal expansion

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23620
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`; associated commits `b4030109e4b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +759/-58, 1162 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +80/-8 (88 lines); hunks: -14,7 +14,8; -25,10 +26,13; symbols: load_weights, _processor_process_images, _processor_process_videos, touching `load_weights, _processor_process_images, _processor_process_videos`; `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +145/-1 (146 lines); hunks: -208,7 +208,8 @@ def test_qwen4_moe_release_config_loads_as_qwen4_exp(tmp_pat...; -219,6 +220,149 @@ def test_qwen4_moe_model_type_resolves_the_multimodal_plac...; symbols: test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_qwen4_exp_input_processor_expands_native_token_ids, _FakeProcessor, touching `test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_qwen4_exp_input_processor_expands_native_token_ids`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +80/-8 (88 lines); hunks: -14,7 +14,8; -25,10 +26,13; symbols: load_weights, _processor_process_images, _processor_process_videos
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +145/-1 (146 lines); hunks: -208,7 +208,8 @@ def test_qwen4_moe_release_config_loads_as_qwen4_exp(tmp_pat...; -219,6 +220,149 @@ def test_qwen4_moe_model_type_resolves_the_multimodal_plac...; symbols: test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_qwen4_exp_input_processor_expands_native_token_ids, _FakeProcessor
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen4_exp.py
@@ -14,7 +14,8 @@
-from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional
+import inspect
+from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple
@@ -25,10 +26,13 @@
+    ExtraProcessedInputs,
+    TextPrompt,
diff -- tests/unittest/_torch/modeling/test_qwen4_exp_support.py
@@ -208,7 +208,8 @@ def test_qwen4_moe_release_config_loads_as_qwen4_exp(tmp_path, language_model_on
-    """Resolve qwen4_moe to the same multimodal placeholders as qwen4_exp."""
+    """Resolve qwen4_moe to the same multimodal placeholders and STRING format as qwen4_exp."""
+    from tensorrt_llm.inputs import ContentFormat
@@ -219,6 +220,149 @@ def test_qwen4_moe_model_type_resolves_the_multimodal_placeholders() -> None:
+    assert registry.get_content_format("qwen4_exp") == ContentFormat.STRING
+    assert registry.get_content_format("qwen4_moe") == ContentFormat.STRING
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +80/-8
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +145/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23694 - [None][perf] Enable Rubin CuTe DSL MoE for Qwen3.8 Flash Next

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23694
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/archs.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/weights.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_cute_dsl_nvfp4_gather_grouped_gemm_act_fusion.py` and 11 files; associated commits `4377158f7446`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +498/-103, 1106 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py` modified +123/-36 (159 lines); hunks: -1,7 +1,7; -10,11 +10,14; symbols: _Fc2HintRunner, CuteDslMoeRunners, _rubin_runners, _runners, touching `_Fc2HintRunner, CuteDslMoeRunners, _rubin_runners`; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py` modified +141/-14 (155 lines); hunks: -12,14 +12,19; -37,6 +42,21; symbols: runners, cute_dsl_experts, _cute_dsl, touching `runners, cute_dsl_experts, _cute_dsl`; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +50/-8 (58 lines); hunks: -150,6 +150,7; -360,6 +361,7; symbols: __init__, post_load_weights, _routed_experts, touching `__init__, post_load_weights, _routed_experts`; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routed_experts.py` modified +41/-12 (53 lines); hunks: -122,17 +122,14 @@ def test_gate_up_input_scale_mismatch_is_refused() -> None:; -204,6 +201,10 @@ def test_second_expert_copy_kept_only_where_its_launches_ca...; symbols: test_gate_up_input_scale_mismatch_is_refused, test_cutedsl_fc1_pairs_up_and_gate_rows_in_64_row_groups, test_cutedsl_fc1_interleaves_the_runner_layout, test_second_expert_copy_kept_only_where_its_launches_can_happen, touching `test_gate_up_input_scale_mismatch_is_refused, test_cutedsl_fc1_pairs_up_and_gate_rows_in_64_row_groups, test_cutedsl_fc1_interleaves_the_runner_layout`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py` modified +123/-36 (159 lines); hunks: -1,7 +1,7; -10,11 +10,14; symbols: _Fc2HintRunner, CuteDslMoeRunners, _rubin_runners, _runners
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py` modified +141/-14 (155 lines); hunks: -12,14 +12,19; -37,6 +42,21; symbols: runners, cute_dsl_experts, _cute_dsl
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +50/-8 (58 lines); hunks: -150,6 +150,7; -360,6 +361,7; symbols: __init__, post_load_weights, _routed_experts
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routed_experts.py` modified +41/-12 (53 lines); hunks: -122,17 +122,14 @@ def test_gate_up_input_scale_mismatch_is_refused() -> None:; -204,6 +201,10 @@ def test_second_expert_copy_kept_only_where_its_launches_ca...; symbols: test_gate_up_input_scale_mismatch_is_refused, test_cutedsl_fc1_pairs_up_and_gate_rows_in_64_row_groups, test_cutedsl_fc1_interleaves_the_runner_layout, test_second_expert_copy_kept_only_where_its_launches_can_happen
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py` modified +30/-2 (32 lines); hunks: -30,6 +30,9; -140,6 +143,7 @@ def _core(; symbols: _core, test_rubin_cutedsl_loader_packs_gate_rows_first, test_a_tep4_rank_runs_its_share_of_the_heads
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py
@@ -1,7 +1,7 @@
-MoE kernels: Renormalize routing (`renorm_moe_routing_op`), the token sort,
+and Rubin MoE kernels: Renormalize routing (`renorm_moe_routing_op`), the token sort,
@@ -10,11 +10,14 @@
+from typing import NamedTuple
-from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
+from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
diff -- tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py
@@ -12,14 +12,19 @@
+from types import SimpleNamespace
+from tensorrt_llm._torch import cute_dsl_utils
+from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fp4_moe_renorm_cute_dsl import (  # noqa: E501
+    prepare_cute_dsl_moe_runners,
+)
@@ -37,6 +42,21 @@
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py
@@ -150,6 +150,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py` modified +123/-36; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +50/-8; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/weights.py` modified +17/-8
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py` modified +141/-14; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routed_experts.py` modified +41/-12; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py` modified +30/-2; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py` modified +7/-3; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_cute_dsl_nvfp4_gather_grouped_gemm_act_fusion.py` modified +3/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routed_experts.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
