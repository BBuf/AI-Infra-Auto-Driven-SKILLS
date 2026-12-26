# TensorRT-LLM Qwen4-Exp (Qwen3.8-Flash-Next) 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `tensorrt_llm/_torch/configs/qwen4_exp.py` | [#18585](https://github.com/NVIDIA/TensorRT-LLM/pull/18585), [#23476](https://github.com/NVIDIA/TensorRT-LLM/pull/23476) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/_vision.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/archs.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664), [#23694](https://github.com/NVIDIA/TensorRT-LLM/pull/23694) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/__init__.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#24187](https://github.com/NVIDIA/TensorRT-LLM/pull/24187) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/deployment.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23723](https://github.com/NVIDIA/TensorRT-LLM/pull/23723), [#24187](https://github.com/NVIDIA/TensorRT-LLM/pull/24187) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/pool.py` | [#24187](https://github.com/NVIDIA/TensorRT-LLM/pull/24187) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/vision.py` | [#24187](https://github.com/NVIDIA/TensorRT-LLM/pull/24187) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/vision_rope.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/weight_table.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/CMakeLists.txt` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fastSplitTopKSample.cu` | [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fastSplitTopKSample.h` | [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fastSplitTopKSampleOp.cpp` | [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fp8BlockMoeTpb.cu` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fp8BlockMoeTpb.h` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fp8BlockMoeTpbOp.cpp` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/fake_ops.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/kernels/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/kernels/moe/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/kernels/moe/blockscaled_contiguous_grouped_gemm_finalize_fusion.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/fused_sigmoid_mul_inplace.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/gelu_erf.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/gelu_tanh.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/silu_and_mul_rows.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/draft_continue_rows__decode.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_c1_prefill_compress_store.py` | [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_canonical_selection.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_cold_index_codec.py` | [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_expand_block_indices.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_fp8_pages_to_bf16__prefill.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_scores_cute__prefill.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_scores_fp8.py` | [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_scores_fp8_cute_flat.py` | [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_scores_groups_cute__decode.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_split_plan__decode.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_topk_hybrid_cute.py` | [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_mtp_reuse_topk.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_nvfp4_pages_to_bf16.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_nvfp4_pages_to_bf16__prefill.py` | [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_nvfp4_verify_ptx.py` | [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_store.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_store__stable_jit.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_kv_store.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_kv_store__stable_jit.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_kv_store_nvfp4.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa__stable_jit.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_decode.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_e4m3_decode.py` | [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_fp8_verify.py` | [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_nvfp4.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_nvfp4_decode.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_nvfp4_verify.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_prefill_compress.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_rollback_planes.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_rowtile_attention_cute.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_sparse_gqa_grouped_cute__decode.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_sparse_gqa_rowtile.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_sparse_gqa_rowtile__prefill.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_sparse_gqa_splitk_cute__decode.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_spec_step_metadata__decode.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_topk_expand_cluster__decode.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_topk_expand_decode.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_topk_rows_cute__prefill.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_topk_select.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_triton_kernels__stable_jit.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qwen4_exp_attn_decode_prologue.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qwen4_exp_attn_decode_prologue__decode.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qwen4_exp_qk_norm_rope.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/spec_rollback_begin__verify.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/spec_rollback_commit.py` | [#21621](https://github.com/NVIDIA/TensorRT-LLM/pull/21621), [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664), [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/verify_step_setup.py` | [#22552](https://github.com/NVIDIA/TensorRT-LLM/pull/22552), [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389), [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/comm/__init__.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/comm/ce_exchange__sp_pair.py` | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) |
| ... | 368 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f)（2026-12-26）
- git 追溯 PR 数: 26
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 26
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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
| 2026-12-16 | [#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) | merged | [None][feat] Add Qwen4-35B-A3B Modeling V2 support on GB300 | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default/modeling.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/test_routing_and_layout.py` |
| 2026-12-16 | [#23947](https://github.com/NVIDIA/TensorRT-LLM/pull/23947) | merged | [TRTLLM-18237][fix] Reject Qwen4-Exp drafters that cannot roll back PLE and QSA state | `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` |
| 2026-12-16 | [#23960](https://github.com/NVIDIA/TensorRT-LLM/pull/23960) | merged | [#23959][fix] Widen row program ID to int64 in Qwen4-Exp hyper_connection Triton kernels | `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py`, `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py` |
| 2026-12-18 | [#23723](https://github.com/NVIDIA/TensorRT-LLM/pull/23723) | merged | [None][feat] Add Qwen4-35B-A3B GB300 curated configs and deployment guide | `tests/unittest/_torch/modeling_v2/models/qwen4_exp/common/_qwen4_35b_a3b_checkpoint.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/deployment.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default/modeling.py` |
| 2026-12-18 | [#23663](https://github.com/NVIDIA/TensorRT-LLM/pull/23663) | merged | [None][perf] Qwen3.8-Flash-Next NVFP4 shared runtime, backend, and Blackwell MoE kernel support | `tensorrt_llm/_torch/modules/qwen4_exp/cache_manager.py`, `tensorrt_llm/_torch/modules/fla/cache_manager.py` |
| 2026-12-19 | [#24130](https://github.com/NVIDIA/TensorRT-LLM/pull/24130) | merged | [TRTLLM-18820][feat] Accept prompt_embeds on DeepSeek-V4 and Qwen4-Exp | `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` |
| 2026-12-21 | [#24187](https://github.com/NVIDIA/TensorRT-LLM/pull/24187) | merged | [None][feat] Add Modeling V2 support for Qwen4-35B-A3B NVFP4 on sm_103 and sm_107 | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/vision.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/pool.py` |
| 2026-12-21 | [#23664](https://github.com/NVIDIA/TensorRT-LLM/pull/23664) | merged | [None][perf] Qwen3.8-Flash-Next NVFP4 Modeling V2: consolidated context, multi-rank decode, and SM103 MoE optimizations | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/dep_a2a_dispatch_fused.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/dep_a2a_combine_fold.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_fp8_verify.py` |
| 2026-12-22 | [#23918](https://github.com/NVIDIA/TensorRT-LLM/pull/23918) | merged | [None][perf] Optimize Modeling V2 Qwen4-35B-A3B FP8 and NVFP4 on GB300 | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fastSplitTopKSample.cu`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/modeling.py` |

## 逐 PR diff 审计卡

### PR #18585 - [None][feat] add Qwen3.8-Flash-Next support

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18585
- 状态/时间: merged / 2026-09-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/qwen4_exp.py`, `tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/modules/qwen4_exp/__init__.py`, `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection.py` 等 13 个文件；关联提交 `02746c52d0b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 62 个文件，+14598/-43，可读 patch 15436 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` added +1291/-0 (1291 lines); hunks: -0,0 +1,1291; symbols: _qwen4_exp_tp_output_reduction_enabled, _validate_qwen4_exp_runtime_config, Qwen4ExpGatedDeltaNet, _postprocess_gdn_output，涉及 `_qwen4_exp_tp_output_reduction_enabled, _validate_qwen4_exp_runtime_config, Qwen4ExpGatedDeltaNet`；`tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py` added +650/-0 (650 lines); hunks: -0,0 +1,650; symbols: _rank_block, _normalize_moe_module_weights, Qwen4ExpHfWeightMapper, should_skip_module，涉及 `_rank_block, _normalize_moe_module_weights, Qwen4ExpHfWeightMapper`；`tensorrt_llm/_torch/configs/qwen4_exp.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: _flatten_qwen4_exp_rope, _normalize_qwen4_exp_layer_types, Qwen4ExpTextConfig, __init__，涉及 `_flatten_qwen4_exp_rope, _normalize_qwen4_exp_layer_types, Qwen4ExpTextConfig`；`tensorrt_llm/_torch/configs/__init__.py` modified +11/-0 (11 lines); hunks: -27,6 +27,11; -73,6 +78,9 @@ def _register_custom_configs_with_transformers() -> None:; symbols: _register_custom_configs_with_transformers，涉及 `_register_custom_configs_with_transformers`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` added +1291/-0 (1291 lines); hunks: -0,0 +1,1291; symbols: _qwen4_exp_tp_output_reduction_enabled, _validate_qwen4_exp_runtime_config, Qwen4ExpGatedDeltaNet, _postprocess_gdn_output
  - `tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py` added +650/-0 (650 lines); hunks: -0,0 +1,650; symbols: _rank_block, _normalize_moe_module_weights, Qwen4ExpHfWeightMapper, should_skip_module
  - `tensorrt_llm/_torch/configs/qwen4_exp.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: _flatten_qwen4_exp_rope, _normalize_qwen4_exp_layer_types, Qwen4ExpTextConfig, __init__
  - `tensorrt_llm/_torch/configs/__init__.py` modified +11/-0 (11 lines); hunks: -27,6 +27,11; -73,6 +78,9 @@ def _register_custom_configs_with_transformers() -> None:; symbols: _register_custom_configs_with_transformers
  - `tensorrt_llm/_torch/models/checkpoints/__init__.py` modified +6/-1 (7 lines); hunks: -1,3 +1,6; -16,6 +19,7
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` added +1291/-0; `tensorrt_llm/_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py` added +650/-0; `tensorrt_llm/_torch/configs/qwen4_exp.py` added +201/-0; `tensorrt_llm/_torch/configs/__init__.py` modified +11/-0; `tensorrt_llm/_torch/models/checkpoints/__init__.py` modified +6/-1; `tensorrt_llm/_torch/models/__init__.py` modified +2/-0
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` added +1384/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/references/mmmu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18823 - [TRTLLM-16182][fix] load the mixed-precision Qwen3.8-Flash-Next NVFP4 checkpoint

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18823
- 状态/时间: merged / 2026-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/modules/qwen4_exp/ple.py`；关联提交 `e1e6bcca3b7c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+129/-59，可读 patch 367 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +2/-1 (3 lines); hunks: -50,7 +50,7; -1119,6 +1119,7 @@ class Qwen4ExpForCausalLM(SpecDecOneEngineForCausalLM[Qwen...; symbols: Qwen4ExpForCausalLM, __init__，涉及 `Qwen4ExpForCausalLM, __init__`；`tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +17/-5 (22 lines); hunks: -28,6 +28,8; -48,6 +50,8; symbols: _uses_ple_host_offload, _uses_scaled_fp8_ngram_table, _first_eos_token_id，涉及 `_uses_ple_host_offload, _uses_scaled_fp8_ngram_table, _first_eos_token_id`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +2/-1 (3 lines); hunks: -50,7 +50,7; -1119,6 +1119,7 @@ class Qwen4ExpForCausalLM(SpecDecOneEngineForCausalLM[Qwen...; symbols: Qwen4ExpForCausalLM, __init__
  - `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +17/-5 (22 lines); hunks: -28,6 +28,8; -48,6 +50,8; symbols: _uses_ple_host_offload, _uses_scaled_fp8_ngram_table, _first_eos_token_id
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +2/-1; `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +17/-5
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/references/mmmu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18883 - [None][perf] fuse decode kernel seams for Qwen3.8-Flash-Next and de-vendor the low-M GEMMs

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18883
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection.py`, `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`, `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py`；关联提交 `f5fabd47d554`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+878/-1538，可读 patch 2953 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +29/-9 (38 lines); hunks: -15,7 +15,7; -51,7 +51,7; symbols: _qwen4_exp_tp_output_reduction_enabled, forward, skip_forward，涉及 `_qwen4_exp_tp_output_reduction_enabled, forward, skip_forward`；`tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py` modified +188/-1 (189 lines); hunks: -446,4 +446,191 @@ def _(; symbols: _, _hc_moe_finalize_combine_norm_kernel, hc_moe_finalize_combine_norm，涉及 `_, _hc_moe_finalize_combine_norm_kernel, hc_moe_finalize_combine_norm`；`tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py` modified +127/-1 (128 lines); hunks: -6,7 +6,17; -298,3 +308,119 @@ def test_combine_norm_rejects_a_reshaped_norm_weight():; symbols: _reference_mix, test_combine_norm_rejects_a_reshaped_norm_weight, test_deferred_moe_finalize_matches_staged_combine_norm_and_graph，涉及 `_reference_mix, test_combine_norm_rejects_a_reshaped_norm_weight, test_deferred_moe_finalize_matches_staged_combine_norm_and_graph`；`tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +102/-0 (102 lines); hunks: -377,6 +377,108 @@ def test_text_model_is_eligible_for_online_eplb() -> None:; symbols: test_text_model_is_eligible_for_online_eplb, test_shared_expert_finalize_defers_only_when_no_collective_follows, finalize, _AllReduce，涉及 `test_text_model_is_eligible_for_online_eplb, test_shared_expert_finalize_defers_only_when_no_collective_follows, finalize`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +29/-9 (38 lines); hunks: -15,7 +15,7; -51,7 +51,7; symbols: _qwen4_exp_tp_output_reduction_enabled, forward, skip_forward
  - `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py` modified +188/-1 (189 lines); hunks: -446,4 +446,191 @@ def _(; symbols: _, _hc_moe_finalize_combine_norm_kernel, hc_moe_finalize_combine_norm
  - `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py` modified +127/-1 (128 lines); hunks: -6,7 +6,17; -298,3 +308,119 @@ def test_combine_norm_rejects_a_reshaped_norm_weight():; symbols: _reference_mix, test_combine_norm_rejects_a_reshaped_norm_weight, test_deferred_moe_finalize_matches_staged_combine_norm_and_graph
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +102/-0 (102 lines); hunks: -377,6 +377,108 @@ def test_text_model_is_eligible_for_online_eplb() -> None:; symbols: test_text_model_is_eligible_for_online_eplb, test_shared_expert_finalize_defers_only_when_no_collective_follows, finalize, _AllReduce
  - `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection.py` modified +78/-1 (79 lines); hunks: -12,12 +12,23; -393,6 +404,72 @@ def combine_and_mix(; symbols: GroupedRMSNorm, combine_and_mix, can_fuse_deferred_moe, combine_deferred_moe_and_mix
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +29/-9; `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py` modified +188/-1; `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection.py` modified +78/-1
  - tests: `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py` modified +127/-1; `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +102/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/sparse/qsa/test_qsa_sparse.py`, `tests/unittest/_torch/modeling/test_qsa_runtime_wiring.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`, `tests/unittest/_torch/modules/test_low_m_gemm.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18921 - [None][feat] support disaggregated serving for Qwen3.8-Flash-Next

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18921
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`；关联提交 `64fbd92b1071`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 32 个文件，+1840/-404，可读 patch 3190 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +23/-5 (28 lines); hunks: -532,13 +532,26 @@ def test_ple_cache_layout_excludes_separate_mtp_draft() ->...; -547,7 +560,13 @@ def test_v2_cache_estimator_counts_ple_lifecycle_state() ->...; symbols: test_ple_cache_layout_excludes_separate_mtp_draft, test_v2_cache_estimator_counts_ple_lifecycle_state，涉及 `test_ple_cache_layout_excludes_separate_mtp_draft, test_v2_cache_estimator_counts_ple_lifecycle_state`；`tensorrt_llm/_torch/disaggregation/resource/kv_extractor.py` modified +202/-212 (414 lines); hunks: -14,10 +14,9; -30,6 +29,7; symbols: KVRegionExtractorV1, __init__, _slot_layout, page_table，涉及 `KVRegionExtractorV1, __init__, _slot_layout`；`tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +135/-73 (208 lines); hunks: -28,6 +28,11; -343,9 +348,18 @@ class MambaPolicy:; symbols: MambaPolicy, __init__, should_send, build_mapper，涉及 `MambaPolicy, __init__, should_send`；`tensorrt_llm/_torch/disaggregation/resource/page.py` modified +66/-20 (86 lines); hunks: -17,14 +17,16; -64,9 +66,11 @@ class MapperKind(IntEnum):; symbols: MapperKind, RoleLayout, PhysicalPool, PoolView，涉及 `MapperKind, RoleLayout, PhysicalPool`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +23/-5 (28 lines); hunks: -532,13 +532,26 @@ def test_ple_cache_layout_excludes_separate_mtp_draft() ->...; -547,7 +560,13 @@ def test_v2_cache_estimator_counts_ple_lifecycle_state() ->...; symbols: test_ple_cache_layout_excludes_separate_mtp_draft, test_v2_cache_estimator_counts_ple_lifecycle_state
  - `tensorrt_llm/_torch/disaggregation/resource/kv_extractor.py` modified +202/-212 (414 lines); hunks: -14,10 +14,9; -30,6 +29,7; symbols: KVRegionExtractorV1, __init__, _slot_layout, page_table
  - `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +135/-73 (208 lines); hunks: -28,6 +28,11; -343,9 +348,18 @@ class MambaPolicy:; symbols: MambaPolicy, __init__, should_send, build_mapper
  - `tensorrt_llm/_torch/disaggregation/resource/page.py` modified +66/-20 (86 lines); hunks: -17,14 +17,16; -64,9 +66,11 @@ class MapperKind(IntEnum):; symbols: MapperKind, RoleLayout, PhysicalPool, PoolView
  - `tensorrt_llm/_torch/disaggregation/resource/utils.py` modified +46/-1 (47 lines); hunks: -15,14 +15,15; -156,6 +157,50 @@ def get_global_layer_ids(layer_group: AttentionLayerGroup)...; symbols: get_global_layer_ids, get_hosted_global_layer_ids, get_replicated_role_layers, find_replicated_role_mismatch
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +23/-5
  - runtime: `tensorrt_llm/_torch/disaggregation/resource/kv_extractor.py` modified +202/-212; `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +135/-73; `tensorrt_llm/_torch/disaggregation/resource/page.py` modified +66/-20; `tensorrt_llm/_torch/disaggregation/resource/utils.py` modified +46/-1; `tensorrt_llm/_torch/disaggregation/native/peer.py` modified +20/-21; `tensorrt_llm/_torch/pyexecutor/kv_cache/mamba_cache_manager.py` modified +39/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/test_disaggregated_serving.py`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`, `tests/integration/test_lists/test-db/l0_gb300.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21015 - [None][test] Add coverage for Qwen4ExpForConditionalGeneration

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21015
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`；关联提交 `186d7f4a71b0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+130/-0，可读 patch 137 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +130/-0 (130 lines); hunks: -228,6 +228,136 @@ def test_text_model_registration_and_defaults() -> None:; symbols: test_text_model_registration_and_defaults, test_conditional_generation_text_forward, prepare_metadata, test_empty_architecture_list_is_not_qwen4_exp，涉及 `test_text_model_registration_and_defaults, test_conditional_generation_text_forward, prepare_metadata`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +130/-0 (130 lines); hunks: -228,6 +228,136 @@ def test_text_model_registration_and_defaults() -> None:; symbols: test_text_model_registration_and_defaults, test_conditional_generation_text_forward, prepare_metadata, test_empty_architecture_list_is_not_qwen4_exp
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +130/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21841 - [None][perf] Reduce Qwen4-Exp PLE padding and workspace

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21841
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/qwen4_exp/ple.py`, `tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py`, `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`, `tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py`；关联提交 `15f734453633`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+618/-26，可读 patch 818 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +257/-4 (261 lines); hunks: -33,6 +33,9; -704,9 +707,259 @@ def record_conv1d(input_tensor, *args, **kwargs):; symbols: record_conv1d, test_ple_attention_dp_row_shard_preserves_local_token_order, test_ple_uniform_layout_with_contexts_matches_joint_short_conv, test_ple_mixed_speculative_workspace_and_rollback，涉及 `record_conv1d, test_ple_attention_dp_row_shard_preserves_local_token_order, test_ple_uniform_layout_with_contexts_matches_joint_short_conv`；`tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py` modified +231/-1 (232 lines); hunks: -2,7 +2,7; -486,13 +486,243 @@ def _(; symbols: _, _packed_short_conv_kernel, _packed_short_conv_state_kernel, can_use_ple_packed_short_conv，涉及 `_, _packed_short_conv_kernel, _packed_short_conv_state_kernel`；`tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +57/-20 (77 lines); hunks: -36,10 +36,12; -174,6 +176,8 @@ class PLEMetadata:; symbols: PLEMetadata, build，涉及 `PLEMetadata, build`；`tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py` modified +73/-1 (74 lines); hunks: -1,6 +1,6; -10,10 +10,12; symbols: test_ple_decode_kernels_replay_in_cuda_graph, _packed_layout, test_ple_packed_short_conv_matches_per_request_conv, test_ple_packed_short_conv_rejects_unsupported_inputs，涉及 `test_ple_decode_kernels_replay_in_cuda_graph, _packed_layout, test_ple_packed_short_conv_matches_per_request_conv`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +257/-4 (261 lines); hunks: -33,6 +33,9; -704,9 +707,259 @@ def record_conv1d(input_tensor, *args, **kwargs):; symbols: record_conv1d, test_ple_attention_dp_row_shard_preserves_local_token_order, test_ple_uniform_layout_with_contexts_matches_joint_short_conv, test_ple_mixed_speculative_workspace_and_rollback
  - `tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py` modified +231/-1 (232 lines); hunks: -2,7 +2,7; -486,13 +486,243 @@ def _(; symbols: _, _packed_short_conv_kernel, _packed_short_conv_state_kernel, can_use_ple_packed_short_conv
  - `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +57/-20 (77 lines); hunks: -36,10 +36,12; -174,6 +176,8 @@ class PLEMetadata:; symbols: PLEMetadata, build
  - `tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py` modified +73/-1 (74 lines); hunks: -1,6 +1,6; -10,10 +10,12; symbols: test_ple_decode_kernels_replay_in_cuda_graph, _packed_layout, test_ple_packed_short_conv_matches_per_request_conv, test_ple_packed_short_conv_rejects_unsupported_inputs
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +257/-4; `tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py` modified +73/-1
  - runtime: `tensorrt_llm/_torch/modules/qwen4_exp/ple_kernels.py` modified +231/-1; `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +57/-20
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`, `tests/unittest/_torch/modules/test_qwen4_exp_ple_kernels.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22085 - [None][fix] Move two Qwen4 unit tests under ops/ and read YAML QA lists in the Modeling V2 CI selection check

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22085
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py`；关联提交 `672e049cc99a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+12/-1，可读 patch 25 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py` renamed +0/-0 (0 lines)；`tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py` renamed +0/-0 (0 lines)。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py` renamed +0/-0 (0 lines)
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py` renamed +0/-0 (0 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py` renamed +0/-0; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py` renamed +0/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/gemm/test_modeling_v2_mid_rows_mm_sync.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/hc/test_modeling_v2_qwen4_exp_hc_decode_rows_tc_sync.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21346 - [None][fix] Qwen3.8-Flash-Next: mask FP8 PLE rows by bytes under attention DP

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21346
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/qwen4_exp/ple.py`, `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`；关联提交 `ad43776e8f65`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+118/-25，可读 patch 204 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +82/-0 (82 lines); hunks: -1018,3 +1018,85 @@ def fake_reducescatter(partial, actual_mapping, dim, sizes):; symbols: fake_reducescatter, test_ple_attention_dp_row_shard_masks_fp8_table, fake_allgather，涉及 `fake_reducescatter, test_ple_attention_dp_row_shard_masks_fp8_table, fake_allgather`；`tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +7/-1 (8 lines); hunks: -942,7 +942,13 @@ def embed(; symbols: embed，涉及 `embed`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +82/-0 (82 lines); hunks: -1018,3 +1018,85 @@ def fake_reducescatter(partial, actual_mapping, dim, sizes):; symbols: fake_reducescatter, test_ple_attention_dp_row_shard_masks_fp8_table, fake_allgather
  - `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +7/-1 (8 lines); hunks: -942,7 +942,13 @@ def embed(; symbols: embed
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modules/test_qwen4_exp_ple.py` modified +82/-0
  - runtime: `tensorrt_llm/_torch/modules/qwen4_exp/ple.py` modified +7/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modules/test_qwen4_exp_ple.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21621 - [None][feat] Qwen3.8-Flash-Next FP8 modeling_v2: one target for TP1/TP2/TEP2/DEP2/TP4/TEP4/DEP4 on GB300

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21621
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/fused_sigmoid_mul_inplace.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_nvfp4.py` 等 33 个文件；关联提交 `5007a5be99e8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 129 个文件，+39967/-198，可读 patch 29135 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: host_table_mode, _warn_fallback, chunk_rows, chunk_range，涉及 `host_table_mode, _warn_fallback, chunk_rows`；`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_gate_conv_inject_norm.py` modified +232/-42 (274 lines); hunks: -31,6 +31,11; -39,6 +44,7; symbols: _rms, _injected_stream, _ple_gate_kernel，涉及 `_rms, _injected_stream, _ple_gate_kernel`；`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py` modified +196/-16 (212 lines); hunks: -11,10 +11,13; -31,6 +34,10; symbols: _qsa_index_scores_visible_split_kernel, _qsa_index_scores_visible_split，涉及 `_qsa_index_scores_visible_split_kernel, _qsa_index_scores_visible_split`；`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py` added +175/-0 (175 lines); hunks: -0,0 +1,175; symbols: socket_name, _peer_uid, OwnedSegment, __init__，涉及 `socket_name, _peer_uid, OwnedSegment`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: host_table_mode, _warn_fallback, chunk_rows, chunk_range
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_gate_conv_inject_norm.py` modified +232/-42 (274 lines); hunks: -31,6 +31,11; -39,6 +44,7; symbols: _rms, _injected_stream, _ple_gate_kernel
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py` modified +196/-16 (212 lines); hunks: -11,10 +11,13; -31,6 +34,10; symbols: _qsa_index_scores_visible_split_kernel, _qsa_index_scores_visible_split
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py` added +175/-0 (175 lines); hunks: -0,0 +1,175; symbols: socket_name, _peer_uid, OwnedSegment, __init__
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_up_gate_mean.py` modified +112/-23 (135 lines); hunks: -195,11 +195,22 @@ class HcUpGateMeanKernel:; -211,6 +222,12 @@ def __init__(; symbols: HcUpGateMeanKernel, __init__, _setup, SharedStorage
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` added +577/-0; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/ple/ple_gate_conv_inject_norm.py` modified +232/-42; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_index_scores.py` modified +196/-16; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/chunk_broker.py` added +175/-0; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/hc/qwen4_exp_hc_up_gate_mean.py` modified +112/-23; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_topk_expand_decode.py` modified +74/-16
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/norm/test_modeling_v2_qwen4_exp_rms_norm_gated_token_major.py` modified +92/-5; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/ple/test_modeling_v2_ple_gate_conv_inject_norm.py` modified +87/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/norm/test_modeling_v2_qwen4_exp_rms_norm_gated_token_major.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/ple/test_modeling_v2_ple_gate_conv_inject_norm.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22517 - [None][feat] modeling_v2 qwen4_exp: store the PLE host table once per host by default

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22517
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py`；关联提交 `6029a0d82298`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+7/-5，可读 patch 44 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +6/-5 (11 lines); hunks: -6,13 +6,14; -41,7 +42,7; symbols: host_table_mode，涉及 `host_table_mode`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +6/-5 (11 lines); hunks: -6,13 +6,14; -41,7 +42,7; symbols: host_table_mode
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +6/-5
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22632 - [None][fix] modeling_v2 qwen4_exp: release a node PLE host table when it is collected

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22632
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py`；关联提交 `a4e0134a94ab`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+53/-31，可读 patch 203 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +41/-26 (67 lines); hunks: -30,6 +30,7; -335,6 +336,28 @@ def close(self) -> None:; symbols: close, _NodeShare, __init__, _all_agree，涉及 `close, _NodeShare, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +41/-26 (67 lines); hunks: -30,6 +30,7; -335,6 +336,28 @@ def close(self) -> None:; symbols: close, _NodeShare, __init__, _all_agree
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py` modified +41/-26
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ple_host_table.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22552 - [None][feat] Qwen3.8-Flash-Next modeling_v2: serve sm_107; NVFP4 tp2/tep2, MTP at dep2, dep8 across nodes

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22552
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/archs.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/fused_sigmoid_mul_inplace.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/gelu_erf.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/gelu_tanh.py` 等 215 个文件；关联提交 `ad10079f11ed`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 231 个文件，+1460/-870，可读 patch 6501 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py` renamed +88/-38 (126 lines); hunks: -3,9 +3,10; -17,14 +18,13; symbols: _declined, test_routing_and_the_target_agree_on_the_gpu, test_mtp_at_every_draft_length_routes_at_dep4, test_dep2_declines_speculation，涉及 `_declined, test_routing_and_the_target_agree_on_the_gpu, test_mtp_at_every_draft_length_routes_at_dep4`；`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` renamed +65/-27 (92 lines); hunks: -1,18 +1,19; -174,6 +175,7; symbols: __init__, _build_dense_copies, _tp_sum_op, tp_sum，涉及 `__init__, _build_dense_copies, _tp_sum_op`；`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/ssm/gdn_cached_replay_cute__verify.py` renamed +67/-13 (80 lines); hunks: -3,7 +3,8; -53,15 +54,16; symbols: cached_replay_update, _tep2_cell, _tep4_cell, GdnCachedReplayCute，涉及 `cached_replay_update, _tep2_cell, _tep4_cell`；`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/routing.py` modified +36/-42 (78 lines); hunks: -2,12 +2,12; -18,36 +18,34; symbols: layout, route, for，涉及 `layout, route, for`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py` renamed +88/-38 (126 lines); hunks: -3,9 +3,10; -17,14 +18,13; symbols: _declined, test_routing_and_the_target_agree_on_the_gpu, test_mtp_at_every_draft_length_routes_at_dep4, test_dep2_declines_speculation
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` renamed +65/-27 (92 lines); hunks: -1,18 +1,19; -174,6 +175,7; symbols: __init__, _build_dense_copies, _tp_sum_op, tp_sum
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/ssm/gdn_cached_replay_cute__verify.py` renamed +67/-13 (80 lines); hunks: -3,7 +3,8; -53,15 +54,16; symbols: cached_replay_update, _tep2_cell, _tep4_cell, GdnCachedReplayCute
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/routing.py` modified +36/-42 (78 lines); hunks: -2,12 +2,12; -18,36 +18,34; symbols: layout, route, for
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp8_block_scale_moe_runner.py` modified +56/-14 (70 lines); hunks: -13,7 +13,8; -64,10 +65,11 @@ def _geom(hidden, inter, num_experts, top_k, offset=0, local...; symbols: _geom, _window, Fp8BlockScaleMoeRunner
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py` renamed +88/-38; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/test_routing_and_layout.py` renamed +44/-25; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py` renamed +50/-15
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` renamed +65/-27; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/ssm/gdn_cached_replay_cute__verify.py` renamed +67/-13; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/routing.py` modified +36/-42; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp8_block_scale_moe_runner.py` modified +56/-14; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_block_scale_moe_renorm_routed.py` modified +38/-15
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/test_routing_and_layout.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23386 - [None][fix] Charge the QSA index-K and position pages in the Qwen4-Exp KV cost estimate

- 状态/时间: merged / 2026-12-07T15:03:39Z

Qwen4-Exp 在注意力页之外还要分配 QSA 索引键和三个 int32 位置坐标。此前混合缓存管理器在分配前漏算这些开销，可能允许超过预算的缓存容量。新估算读取目标模型或独立 MTP 草稿在本阶段实际拥有的注意力层数。每个本地注意力层分别计入索引键，位置坐标在同一 token 上共享一次；每块预留 16 字节打包步长，向上取整到每 token 的开销。

```python
return slope + side_bytes, intercept, page_bytes
```

本地只有循环层、稀疏算法不同或模型不同的配置继续沿用原有估算。若基类隐式给出斜率，新实现先求得显式每 token 开销。上游用例每块 32 个 token，每层索引载荷 64 字节、位置坐标 12 字节；目标有两个注意力层，独立草稿只有一个。两者斜率增量分别应为 140 和 76 字节载荷，外加最多一字节打包余量。最终修订报告了 CPU 用例，GB300 记录来自较早修订。[完整 diff，共 118 行，两个文件，+84/−1](https://github.com/NVIDIA/TensorRT-LLM/pull/23386/files) · [估算与分配代码](https://github.com/NVIDIA/TensorRT-LLM/blob/a61f5877417d18c0eb4f71e7f85a2fb98b256486/tensorrt_llm/_torch/modules/qwen4_exp/cache_manager.py#L1093-L1133)。

### PR #22994 - [None][fix] Qwen3.8-Flash-Next NVFP4 hc first decode kernel: no peer shared-memory load in flight at the cluster exit

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22994
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py`；关联提交 `68f6a074d3a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+322/-13，可读 patch 390 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py` modified +294/-0 (294 lines); hunks: -5,11 +5,15; -93,3 +97,293 @@ def test_cuda_graph_capture_and_replay(rows) -> None:; symbols: test_cuda_graph_capture_and_replay, _callee, _parents, _outer，涉及 `test_cuda_graph_capture_and_replay, _callee, _parents`；`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py` modified +28/-13 (41 lines); hunks: -84,14 +84,16 @@ def _mapa(addr, rank, *, loc=None, ip=None):; -455,8 +457,9 @@ class SharedStorage:; symbols: _mapa, _ld_dsmem_f32, _ld_dsmem_f32_if, SharedStorage，涉及 `_mapa, _ld_dsmem_f32, _ld_dsmem_f32_if`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py` modified +294/-0 (294 lines); hunks: -5,11 +5,15; -93,3 +97,293 @@ def test_cuda_graph_capture_and_replay(rows) -> None:; symbols: test_cuda_graph_capture_and_replay, _callee, _parents, _outer
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py` modified +28/-13 (41 lines); hunks: -84,14 +84,16 @@ def _mapa(addr, rank, *, loc=None, ip=None):; -455,8 +457,9 @@ class SharedStorage:; symbols: _mapa, _ld_dsmem_f32, _ld_dsmem_f32_if, SharedStorage
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py` modified +294/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/ops/hc/qwen4_exp_hc_decode_tc_first__decode.py` modified +28/-13
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/hc/test_modeling_v2_qwen4_exp_hc_decode_tc_first__decode.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23476 - [None][feat] Add Qwen4-35B-A3B model support and RTX PRO 6000 recipes

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23476
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/qwen4_exp.py`, `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`；关联提交 `8629ecdf7d6b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+268/-20，可读 patch 451 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +70/-1 (71 lines); hunks: -1284,13 +1284,82 @@ def load_weights(; symbols: load_weights, _processor_process_images, _processor_process_videos, _add_processor_mixin_helpers，涉及 `load_weights, _processor_process_images, _processor_process_videos`；`tensorrt_llm/_torch/configs/qwen4_exp.py` modified +3/-5 (8 lines); hunks: -115,6 +115,7 @@ def __init__(self, **kwargs: object) -> None:; -154,6 +155,7 @@ def __init__(; symbols: __init__, is，涉及 `__init__, is`；`tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +62/-0 (62 lines); hunks: -159,6 +159,68 @@ def test_composite_config_preserves_vision_without_remote_c...; symbols: test_composite_config_preserves_vision_without_remote_code, test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_fp8_config_preserves_mtp_exclusions，涉及 `test_composite_config_preserves_vision_without_remote_code, test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +70/-1 (71 lines); hunks: -1284,13 +1284,82 @@ def load_weights(; symbols: load_weights, _processor_process_images, _processor_process_videos, _add_processor_mixin_helpers
  - `tensorrt_llm/_torch/configs/qwen4_exp.py` modified +3/-5 (8 lines); hunks: -115,6 +115,7 @@ def __init__(self, **kwargs: object) -> None:; -154,6 +155,7 @@ def __init__(; symbols: __init__, is
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +62/-0 (62 lines); hunks: -159,6 +159,68 @@ def test_composite_config_preserves_vision_without_remote_c...; symbols: test_composite_config_preserves_vision_without_remote_code, test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_fp8_config_preserves_mtp_exclusions
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +70/-1; `tensorrt_llm/_torch/configs/qwen4_exp.py` modified +3/-5
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +62/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23620 - [None][fix] Preserve Qwen4 structured content parts and native token-ID multimodal expansion

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23620
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`；关联提交 `b4030109e4b9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+759/-58，可读 patch 1162 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +80/-8 (88 lines); hunks: -14,7 +14,8; -25,10 +26,13; symbols: load_weights, _processor_process_images, _processor_process_videos，涉及 `load_weights, _processor_process_images, _processor_process_videos`；`tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +145/-1 (146 lines); hunks: -208,7 +208,8 @@ def test_qwen4_moe_release_config_loads_as_qwen4_exp(tmp_pat...; -219,6 +220,149 @@ def test_qwen4_moe_model_type_resolves_the_multimodal_plac...; symbols: test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_qwen4_exp_input_processor_expands_native_token_ids, _FakeProcessor，涉及 `test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_qwen4_exp_input_processor_expands_native_token_ids`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +80/-8 (88 lines); hunks: -14,7 +14,8; -25,10 +26,13; symbols: load_weights, _processor_process_images, _processor_process_videos
  - `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +145/-1 (146 lines); hunks: -208,7 +208,8 @@ def test_qwen4_moe_release_config_loads_as_qwen4_exp(tmp_pat...; -219,6 +220,149 @@ def test_qwen4_moe_model_type_resolves_the_multimodal_plac...; symbols: test_qwen4_moe_release_config_loads_as_qwen4_exp, test_qwen4_moe_model_type_resolves_the_multimodal_placeholders, test_qwen4_exp_input_processor_expands_native_token_ids, _FakeProcessor
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +80/-8
  - tests: `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +145/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23694 - [None][perf] Enable Rubin CuTe DSL MoE for Qwen3.8 Flash Next

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23694
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/archs.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/weights.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_cute_dsl_nvfp4_gather_grouped_gemm_act_fusion.py` 等 11 个文件；关联提交 `4377158f7446`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+498/-103，可读 patch 1106 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py` modified +123/-36 (159 lines); hunks: -1,7 +1,7; -10,11 +10,14; symbols: _Fc2HintRunner, CuteDslMoeRunners, _rubin_runners, _runners，涉及 `_Fc2HintRunner, CuteDslMoeRunners, _rubin_runners`；`tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py` modified +141/-14 (155 lines); hunks: -12,14 +12,19; -37,6 +42,21; symbols: runners, cute_dsl_experts, _cute_dsl，涉及 `runners, cute_dsl_experts, _cute_dsl`；`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +50/-8 (58 lines); hunks: -150,6 +150,7; -360,6 +361,7; symbols: __init__, post_load_weights, _routed_experts，涉及 `__init__, post_load_weights, _routed_experts`；`tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routed_experts.py` modified +41/-12 (53 lines); hunks: -122,17 +122,14 @@ def test_gate_up_input_scale_mismatch_is_refused() -> None:; -204,6 +201,10 @@ def test_second_expert_copy_kept_only_where_its_launches_ca...; symbols: test_gate_up_input_scale_mismatch_is_refused, test_cutedsl_fc1_pairs_up_and_gate_rows_in_64_row_groups, test_cutedsl_fc1_interleaves_the_runner_layout, test_second_expert_copy_kept_only_where_its_launches_can_happen，涉及 `test_gate_up_input_scale_mismatch_is_refused, test_cutedsl_fc1_pairs_up_and_gate_rows_in_64_row_groups, test_cutedsl_fc1_interleaves_the_runner_layout`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py` modified +123/-36 (159 lines); hunks: -1,7 +1,7; -10,11 +10,14; symbols: _Fc2HintRunner, CuteDslMoeRunners, _rubin_runners, _runners
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py` modified +141/-14 (155 lines); hunks: -12,14 +12,19; -37,6 +42,21; symbols: runners, cute_dsl_experts, _cute_dsl
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +50/-8 (58 lines); hunks: -150,6 +150,7; -360,6 +361,7; symbols: __init__, post_load_weights, _routed_experts
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routed_experts.py` modified +41/-12 (53 lines); hunks: -122,17 +122,14 @@ def test_gate_up_input_scale_mismatch_is_refused() -> None:; -204,6 +201,10 @@ def test_second_expert_copy_kept_only_where_its_launches_ca...; symbols: test_gate_up_input_scale_mismatch_is_refused, test_cutedsl_fc1_pairs_up_and_gate_rows_in_64_row_groups, test_cutedsl_fc1_interleaves_the_runner_layout, test_second_expert_copy_kept_only_where_its_launches_can_happen
  - `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py` modified +30/-2 (32 lines); hunks: -30,6 +30,9; -140,6 +143,7 @@ def _core(; symbols: _core, test_rubin_cutedsl_loader_packs_gate_rows_first, test_a_tep4_rank_runs_its_share_of_the_heads
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/fp4_moe_renorm_cute_dsl.py` modified +123/-36; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +50/-8; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/weights.py` modified +17/-8
  - tests: `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py` modified +141/-14; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routed_experts.py` modified +41/-12; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py` modified +30/-2; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py` modified +7/-3; `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_cute_dsl_nvfp4_gather_grouped_gemm_act_fusion.py` modified +3/-4
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/moe/test_modeling_v2_fp4_moe_renorm_cute_dsl.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routed_experts.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_core_layout.py`, `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_routing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23389 - [None][feat] Add Qwen4-35B-A3B Modeling V2 support on GB300

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23389
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/deployment.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/vision_rope.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/weight_table.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/CMakeLists.txt` 等 133 个文件；关联提交 `4a500d9b92e2`
- 自动提取（不是人工审计）: GitHub files API，168 个文件，+27436/-16895，可读补丁 34223 行。

- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/modeling.py` added +6740/-0 (6740 lines)
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default/modeling.py` added +6555/-0 (6555 lines)
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/test_routing_and_layout.py` modified +0/-1551 (1551 lines); hunks: -3,16 +3,13; -21,16 +18,10; symbols: test_breakable_prefill_cuda_graph_resolves_without_warnings, _mtp, _core, test_the_tp_sum_runs_at_the_engines_allreduce_strategy
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/attention/test_modeling_v2_qsa_entries.py` renamed +503/-948 (1451 lines); hunks: -1,15 +1,16; -18,85 +19,80; symbols: refill, check, _check_draft_continue_select, _check_sparse_gqa_splitk
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/ssm/test_modeling_v2_gdn_chunk_replay_conv_entries.py` added +1316/-0 (1316 lines); hunks: -0,0 +1,1316; symbols: _scattered, _check, _ArrayInterface, __init__
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/test_weights.py` removed +0/-1244 (1244 lines); hunks: -1,1244 +0,0; symbols: checkpoint, index, stored, id_space
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_weight_shards.py` removed +0/-1119 (1119 lines); hunks: -1,1119 +0,0; symbols: checkpoint, stored, configs, _mapping
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/test_moe_and_dense_ops.py` modified +64/-1021 (1085 lines); hunks: -1,1055 +1,98; symbols: _seed, _moe_compare, _weights, _stack_window

```diff
diff -- tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/test_routing_and_layout.py
@@ -3,16 +3,13 @@
-import contextlib
-from types import SimpleNamespace
-from tensorrt_llm._torch.configs import Qwen4ExpTextConfig, Qwen4ExpVisionConfig
@@ -21,16 +18,10 @@
-from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default import (  # noqa: E501
-    pool as P,
diff -- tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/attention/test_modeling_v2_qsa_entries.py
@@ -1,15 +1,16 @@
-"""GPU tests for the FP8 target's attention entries other than `thop_attention`: every
-certified cell against the entry's `reference` over the engine's paged state, plus the TP index
-split, captured stores, kernels without cells, the call sites, the rows a draft-extend step
-attends, the plans the grouped entry's first call compiles and the FP8 KV range probe."""
+"""GPU tests for the QSA attention entries the FP8 ModelCores run (`qsa_paged_index_store__stable_jit`,
+`qsa_paged_kv_store__stable_jit`, `qsa_paged_sparse_gqa__stable_jit` and their kernels in
diff -- tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/ssm/test_modeling_v2_gdn_chunk_replay_conv_entries.py
@@ -0,0 +1,1316 @@
```

### PR #23947 - [TRTLLM-18237][fix] Reject Qwen4-Exp drafters that cannot roll back PLE and QSA state

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23947
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`；关联提交 `4e01526d0ee5`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+110/-15，可读补丁 185 行。

- `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +20/-4 (24 lines); hunks: -24,6 +24,7; -1167,10 +1168,25 @@ def __init__(self, model_config: ModelConfig[PretrainedC...; symbols: __init__
- `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +85/-2 (87 lines); hunks: -11,6 +11,18; -1019,7 +1031,7 @@ def test_v2_cache_estimator_charges_the_qsa_pages(is_draft...; symbols: _text_config_dict, test_v2_cache_estimator_charges_the_qsa_pages, test_runtime_config_rejects_unsupported_semantics, test_rejects_unsupported_speculative_decoding

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen4_exp.py
@@ -24,6 +24,7 @@
+from ..._errors import UnsupportedError
@@ -1167,10 +1168,25 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig]):
-        if spec_config is not None and spec_config.spec_dec_mode.is_mtp_one_model():
-            # The checkpoint contains one trained layer. Multi-token drafting
-            # replays that layer recurrently rather than expecting distinct weights.
-            model_config.pretrained_config.num_nextn_predict_layers = 1
diff -- tests/unittest/_torch/modeling/test_qwen4_exp_support.py
@@ -11,6 +11,18 @@
+from tensorrt_llm._errors import UnsupportedError
+from tensorrt_llm.llmapi.llm_args import (
+    DecodingBaseConfig,
+    DFlashDecodingConfig,
+    Eagle3DecodingConfig,
+    MTPDecodingConfig,
```

### PR #23960 - [#23959][fix] Widen row program ID to int64 in Qwen4-Exp hyper_connection Triton kernels

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23960
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py`, `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py`；关联提交 `fc56f204f16d`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+338/-5，可读补丁 389 行。

- `tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py` modified +333/-0 (333 lines); hunks: -7,6 +7,11; -424,3 +429,331 @@ def test_deferred_moe_finalize_matches_staged_combine_norm...; symbols: test_deferred_moe_finalize_matches_staged_combine_norm_and_graph, test_qwen4_exp_hc_kernels_int64_row_offsets, _reset_slab
- `tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py` modified +5/-5 (10 lines); hunks: -44,7 +44,7 @@ def _hc_silu_kernel(; -111,7 +111,7 @@ def _hc_gate_mix_kernel(; symbols: _hc_silu_kernel, _hc_gate_mix_kernel, _hc_combine_kernel, _hc_combine_norm_kernel

```diff
diff -- tests/unittest/_torch/modules/test_qwen4_exp_hyper_connection.py
@@ -7,6 +7,11 @@
+    _hc_combine_kernel,
+    _hc_combine_norm_kernel,
+    _hc_gate_mix_kernel,
+    _hc_moe_finalize_combine_norm_kernel,
+    _hc_silu_kernel,
@@ -424,3 +429,331 @@ def test_deferred_moe_finalize_matches_staged_combine_norm_and_graph(
diff -- tensorrt_llm/_torch/modules/qwen4_exp/hyper_connection_kernels.py
@@ -44,7 +44,7 @@ def _hc_silu_kernel(
-    row = tl.program_id(0)
+    row = tl.program_id(0).to(tl.int64)
@@ -111,7 +111,7 @@ def _hc_gate_mix_kernel(
-    row = tl.program_id(0)
+    row = tl.program_id(0).to(tl.int64)
@@ -207,7 +207,7 @@ def _hc_combine_kernel(
```

### PR #23723 - [None][feat] Add Qwen4-35B-A3B GB300 curated configs and deployment guide

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23723
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/deployment.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/routing.py`, `tests/integration/defs/accuracy/modeling_v2/qwen4_exp/_qwen4_35b_a3b.py` 等 9 个文件；关联提交 `59c1bd9c676a`
- 自动提取（不是人工审计）: GitHub files API，22 个文件，+440/-187，可读补丁 1045 行。

- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/common/_qwen4_35b_a3b_checkpoint.py` modified +51/-0 (51 lines); hunks: -275,6 +275,33 @@ def mtp_options(draft: int, **fields) -> dict:; -387,6 +414,30 @@ def mtp_options(draft: int, **fields) -> dict:; symbols: mtp_options
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/deployment.py` modified +23/-8 (31 lines); hunks: -25,7 +25,7; -404,14 +404,29 @@ def check_deployment(; symbols: check_deployment
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default/modeling.py` modified +8/-10 (18 lines); hunks: -106,11 +106,7; -259,6 +255,7; symbols: forward, ModelingV2Qwen435bA3bBf16Sm103Default, validate_request, set_guided_decoder
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/modeling.py` modified +8/-10 (18 lines); hunks: -113,11 +113,7; -269,6 +265,7; symbols: forward, ModelingV2Qwen435bA3bFp8Sm103Default, validate_request, set_guided_decoder
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default/test_routing.py` modified +14/-1 (15 lines); hunks: -65,7 +65,7 @@ def test_claimed_deployments_and_profiles(ckpt, monkeypatch, c...; -191,3 +191,16 @@ def test_checkpoint_shape_lora_and_quantization_boundaries(...; symbols: test_claimed_deployments_and_profiles, test_checkpoint_shape_lora_and_quantization_boundaries, test_set_guided_decoder_forwards_to_spec_worker
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/test_routing.py` modified +14/-1 (15 lines); hunks: -63,7 +63,7 @@ def test_claimed_deployments_and_profiles(ckpt, monkeypatch, c...; -194,3 +194,16 @@ def test_block_major_decode_moe_condition():; symbols: test_claimed_deployments_and_profiles, test_block_major_decode_moe_condition, test_set_guided_decoder_forwards_to_spec_worker
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/routing.py` modified +5/-6 (11 lines); hunks: -14,12 +14,11
- `tests/integration/defs/accuracy/modeling_v2/qwen4_exp/_qwen4_35b_a3b.py` modified +22/-74 (96 lines); hunks: -21,13 +21,12; -56,6 +55,17; symbols: curated_config, _merged, acceptance_length, gsm8k

```diff
diff -- tests/unittest/_torch/modeling_v2/models/qwen4_exp/common/_qwen4_35b_a3b_checkpoint.py
@@ -275,6 +275,33 @@ def mtp_options(draft: int, **fields) -> dict:
+    (
+        "tp1-encoder-cuda-graph-disabled-mm",
+        "tp1",
+        {},
+        dict(
+            disable_mm_encoder=True,
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/deployment.py
@@ -25,7 +25,7 @@
-from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
+from tensorrt_llm.llmapi.llm_args import MultimodalEncoderSchedulingPolicy, PrefillCudaGraphBackend
@@ -404,14 +404,29 @@ def check_deployment(
-    if not disable_mm_encoder and getattr(
-        llm_args.multimodal_config, "vision_gpu_normalize", False
-    ):
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default/modeling.py
@@ -106,11 +106,7 @@
```

### PR #23663 - [None][perf] Qwen3.8-Flash-Next NVFP4 shared runtime, backend, and Blackwell MoE kernel support

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23663
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/qwen4_exp/cache_manager.py`；关联提交 `210571bce75f`
- 自动提取（不是人工审计）: GitHub files API，44 个文件，+6188/-378，可读补丁 8477 行。

- `tensorrt_llm/_torch/modules/qwen4_exp/cache_manager.py` modified +294/-27 (321 lines); hunks: -5,6 +5,7; -27,6 +28,7; symbols: _env_on, qsa_hot_compact_index_enabled, _qsa_c1_tail_bytes_per_slot, Qwen4ExpHybridCacheManager
- `tensorrt_llm/_torch/modules/fla/cache_manager.py` modified +2/-0 (2 lines); hunks: -525,6 +525,7 @@ class GDNCachedReplayState(GDNReplayState):; -730,6 +731,7 @@ def commit_all_layers(self, attention_metadata: object, num_...; symbols: GDNCachedReplayState, __init__, commit_all_layers

```diff
diff -- tensorrt_llm/_torch/modules/qwen4_exp/cache_manager.py
@@ -5,6 +5,7 @@
+import os
@@ -27,6 +28,7 @@
+    GDNCachedReplayState,
@@ -84,6 +86,34 @@
+# Compact hot-tier QSA index (C1): per-sequence trailing raw keys (<=3 tokens/layer)
+# and per-layer group-first coordinates, stored in PG1 alongside GDN/PLE recurrent state.
diff -- tensorrt_llm/_torch/modules/fla/cache_manager.py
@@ -525,6 +525,7 @@ class GDNCachedReplayState(GDNReplayState):
+        self.tune_small_batch_commit = False
@@ -730,6 +731,7 @@ def commit_all_layers(self, attention_metadata: object, num_decodes: int) -> Non
+            tune_small_batch_commit=self.tune_small_batch_commit,
```

### PR #24130 - [TRTLLM-18820][feat] Accept prompt_embeds on DeepSeek-V4 and Qwen4-Exp

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24130
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_qwen4_exp.py`, `tests/unittest/_torch/modeling/test_qwen4_exp_support.py`；关联提交 `5bfcc1c93279`
- 自动提取（不是人工审计）: GitHub files API，9 个文件，+222/-18，可读补丁 428 行。

- `tensorrt_llm/_torch/models/modeling_qwen4_exp.py` modified +8/-3 (11 lines); hunks: -1166,6 +1166,14 @@ class Qwen4ExpForCausalLM(SpecDecOneEngineForCausalLM[Qwe...; -1464,9 +1472,6 @@ def _attach_multimodal_embeddings_impl(; symbols: Qwen4ExpForCausalLM, prompt_embeds_model_inputs, __init__, _attach_multimodal_embeddings_impl
- `tests/unittest/_torch/modeling/test_qwen4_exp_support.py` modified +54/-6 (60 lines); hunks: -528,12 +528,17 @@ def test_text_model_registration_and_defaults() -> None:; -542,8 +547,9 @@ def test_conditional_generation_text_forward() -> None:; symbols: test_text_model_registration_and_defaults, test_conditional_generation_text_forward

```diff
diff -- tensorrt_llm/_torch/models/modeling_qwen4_exp.py
@@ -1166,6 +1166,14 @@ class Qwen4ExpForCausalLM(SpecDecOneEngineForCausalLM[Qwen4ExpModel, PretrainedC
+    supports_prompt_embeds = True
+    def prompt_embeds_model_inputs(
+        self, input_ids: torch.Tensor, embed_rows: torch.Tensor
+    ) -> dict[str, torch.Tensor]:
+        """Per-layer n-gram embeddings read ids; embedding rows use their placeholder id."""
+        return {"orig_input_ids": input_ids}
diff -- tests/unittest/_torch/modeling/test_qwen4_exp_support.py
@@ -528,12 +528,17 @@ def test_text_model_registration_and_defaults() -> None:
-def test_conditional_generation_text_forward() -> None:
+@pytest.mark.parametrize("ple", [False, True], ids=["no_ple", "ple"])
+def test_conditional_generation_text_forward(ple: bool, monkeypatch) -> None:
-    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
+    from tensorrt_llm._torch.models.modeling_qwen4_exp import (
+        Qwen4ExpForConditionalGeneration,
```

### PR #24187 - [None][feat] Add Modeling V2 support for Qwen4-35B-A3B NVFP4 on sm_103 and sm_107

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24187
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/deployment.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/pool.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/vision.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/bf16_moe_runner.py` 等 22 个文件；关联提交 `359c456b9dfa`
- 自动提取（不是人工审计）: GitHub files API，34 个文件，+7837/-1373，可读补丁 2783 行。

- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_nvfp4__sm_10x__default/modeling.py` added +6780/-0 (6780 lines)
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/vision.py` removed +0/-710 (710 lines); hunks: -1,710 +0,0; symbols: _VisionBlockWeights, _VisionWeights, _vision_views, _frame_calls
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/pool.py` removed +0/-581 (581 lines); hunks: -1,581 +0,0; symbols: PoolGeometry, conv_sections, kv_block_scales, index_page_bytes
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_nvfp4__sm_10x__default/weights.py` added +555/-0 (555 lines); hunks: -0,0 +1,555; symbols: _qkv_blocks, _in_proj, _conv, _cat_rows
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_nvfp4__sm_10x__default/test_routing.py` added +172/-0 (172 lines); hunks: -0,0 +1,172; symbols: ckpt, test_claimed_layouts_and_default_routing, test_claimed_feature_profiles, test_unsupported_deployments_decline
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/common/_qwen4_35b_a3b_checkpoint.py` modified +37/-3 (40 lines); hunks: -121,6 +121,27; -153,16 +174,29 @@ def on_sm103(monkeypatch):; symbols: on_sm103, write_checkpoint, mtp_options
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/routing.py` modified +23/-9 (32 lines); hunks: -2,23 +2,26; -141,6 +144,17 @@ def route(; symbols: route
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/common/deployment.py` modified +16/-3 (19 lines); hunks: -25,7 +25,11; -301,6 +305,8 @@ def check_deployment(; symbols: check_deployment

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/vision.py
@@ -1,710 +0,0 @@
-# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-# SPDX-License-Identifier: Apache-2.0
-"""The vision tower and the multimodal splice's host bookkeeping.
-The checkpoint's 27-block bf16 ViT and its 2x2 patch merger turn a request's media into one
-`[rows, hidden]` row per placeholder token, which the prefill target's `_splice` writes over the
-token embedding. Every rank holds the whole tower and runs it eagerly, outside any captured graph,
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/pool.py
@@ -1,581 +0,0 @@
-# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-# SPDX-License-Identifier: Apache-2.0
-"""The KV cache manager's pools as one rank of this ModelCore sees them, and their contract.
-Every rank builds the stock ``Qwen4ExpHybridCacheManager``, a KV cache manager V2 (which QSA
-requires). `pool_geometry` derives the per-rank shapes it allocates:
-===================  ============================================  =============================
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_nvfp4__sm_10x__default/weights.py
@@ -0,0 +1,555 @@
```

### PR #23664 - [None][perf] Qwen3.8-Flash-Next NVFP4 Modeling V2: consolidated context, multi-rank decode, and SM103 MoE optimizations

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23664
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/archs.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/activation/silu_and_mul_rows.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_c1_prefill_compress_store.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_cold_index_codec.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_scores_fp8.py` 等 157 个文件；关联提交 `7f2f43b77a41`
- 自动提取（不是人工审计）: GitHub files API，174 个文件，+43185/-869，可读补丁 37925 行。

- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/dep_a2a_dispatch_fused.py` added +3025/-0 (3025 lines)
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/dep_a2a_combine_fold.py` added +2816/-0 (2816 lines)
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_fp8_verify.py` added +2541/-0 (2541 lines)
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/cd_fc2_k2.py` added +2389/-0 (2389 lines); hunks: -0,0 +1,2389; symbols: Sm100BlockScaledContiguousGroupedGemmKernel, implements, __init__, _setup_attributes
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_topk_hybrid_cute.py` added +2055/-0 (2055 lines); hunks: -0,0 +1,2055; symbols: _fence_before, _fence_after, _f32_to_i32, _i32_to_f32
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_scores_fp8.py` added +1252/-0 (1252 lines); hunks: -0,0 +1,1252; symbols: _anchors_to_fp8_kernel, _fp8_view, _is_compact_index_cache, index_anchors_to_fp8
- `tests/unittest/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/test_decode_dispatch.py` added +1027/-0 (1027 lines); hunks: -0,0 +1,1027; symbols: _scores_calls, triton_op, test_index_scores_dispatch, test_index_scores_tep4_rows
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_paged_sparse_gqa_e4m3_decode.py` added +997/-0 (997 lines); hunks: -0,0 +1,997; symbols: _ir, _asm, _unpack_i32, _cp16z

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/cd_fc2_k2.py
@@ -0,0 +1,2389 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_topk_hybrid_cute.py
@@ -0,0 +1,2055 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""1-sweep hybrid QSA context index scoring + top-512 selection + 4x token expansion in CuTe DSL.
+Three kernels using a single e4m3 tcgen05 MMA sweep over the paged index cache:
+  1. `_IndexTableAndGmaxKernel`: scores `[rows, width]` against e4m3 index anchors via tcgen05,
+     writing the fp32 score table (64-bit byte-addressed) and per-lane 16-tile running maxima
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_index_scores_fp8.py
@@ -0,0 +1,1252 @@
```

### PR #23918 - [None][perf] Optimize Modeling V2 Qwen4-35B-A3B FP8 and NVFP4 on GB300

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23918
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fastSplitTopKSample.cu`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fastSplitTopKSample.h`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fastSplitTopKSampleOp.cpp`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fp8BlockMoeTpb.cu` 等 56 个文件；关联提交 `71cef84b7caa`
- 自动提取（不是人工审计）: GitHub files API，57 个文件，+13056/-684，可读补丁 14297 行。

- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fastSplitTopKSample.cu` added +2255/-0 (2255 lines); hunks: -0,0 +1,2255
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_nvfp4__sm_10x__default/modeling.py` modified +1506/-137 (1643 lines)
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/modeling.py` modified +1295/-172 (1467 lines); hunks: -99,6 +99,7; -109,10 +110,12; symbols: _context_index_scores, _own_ipc, _tp_sum_lamport
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/moe_prefill_grouped__prefill.py` modified +1065/-13 (1078 lines); hunks: -11,10 +11,23; -350,9 +363,8 @@ def tile_bound(rows: int, local: int, topk: int = TOPK) -> int:; symbols: tile_bound, _plan, _plan_prefix, fc2g
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/comm/out_proj_tp_sum__tp_sum.py` added +931/-0 (931 lines); hunks: -0,0 +1,931; symbols: _epilogue_smem_bytes, fused_tactic, reachable_rows, _st_next_slot_lanes
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/comm/lamport_tp_sum__tp_sum.py` added +591/-0 (591 lines); hunks: -0,0 +1,591; symbols: max_rows, _asm, _v, _struct
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/comm/logits_allgather__lm_head.py` added +574/-0 (574 lines); hunks: -0,0 +1,574; symbols: packets, slot_and_tag, _st_release_sys_b64, _ld_acquire_sys_b64
- `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/attention/qsa_nvfp4_pages_to_bf16__prefill.py` added +513/-0 (513 lines); hunks: -0,0 +1,513; symbols: _spec, _e2m1_bytes_times_scale_bf16x2, _load_role_page, _store_role_page

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/csrc/fastSplitTopKSample.cu
@@ -0,0 +1,2255 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default/modeling.py
@@ -99,6 +99,7 @@
+import weakref
@@ -109,10 +110,12 @@
+from tensorrt_llm._torch.distributed import allgather as _lm_head_allgather
+from tensorrt_llm._torch.modeling_v2._native import load_family_ops
@@ -258,7 +261,7 @@
-from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/ops/moe/moe_prefill_grouped__prefill.py
@@ -11,10 +11,23 @@
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
