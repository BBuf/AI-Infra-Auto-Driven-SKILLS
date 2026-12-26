# TensorRT-LLM DeepSeek V4 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu` | [#16028](https://github.com/NVIDIA/TensorRT-LLM/pull/16028), [#18723](https://github.com/NVIDIA/TensorRT-LLM/pull/18723), [#21438](https://github.com/NVIDIA/TensorRT-LLM/pull/21438) |
| `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.h` | [#16028](https://github.com/NVIDIA/TensorRT-LLM/pull/16028) |
| `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` | [#15390](https://github.com/NVIDIA/TensorRT-LLM/pull/15390), [#15717](https://github.com/NVIDIA/TensorRT-LLM/pull/15717), [#17273](https://github.com/NVIDIA/TensorRT-LLM/pull/17273), [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727) |
| `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h` | [#15390](https://github.com/NVIDIA/TensorRT-LLM/pull/15390), [#15717](https://github.com/NVIDIA/TensorRT-LLM/pull/15717), [#17273](https://github.com/NVIDIA/TensorRT-LLM/pull/17273), [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727) |
| `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/trtllmGen_fmha_export/Dsv4Constants.h` | [#16036](https://github.com/NVIDIA/TensorRT-LLM/pull/16036), [#18183](https://github.com/NVIDIA/TensorRT-LLM/pull/18183) |
| `cpp/tensorrt_llm/thop/deepseekV4BlockTableOp.cpp` | [#16028](https://github.com/NVIDIA/TensorRT-LLM/pull/16028) |
| `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` | [#15390](https://github.com/NVIDIA/TensorRT-LLM/pull/15390), [#15717](https://github.com/NVIDIA/TensorRT-LLM/pull/15717), [#17273](https://github.com/NVIDIA/TensorRT-LLM/pull/17273), [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727) |
| `cpp/tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest.cpp` | [#19025](https://github.com/NVIDIA/TensorRT-LLM/pull/19025), [#20054](https://github.com/NVIDIA/TensorRT-LLM/pull/20054) |
| `docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md` | [#16539](https://github.com/NVIDIA/TensorRT-LLM/pull/16539) |
| `examples/configs/curated/deepseek-v4-pro-latency.yaml` | [#15919](https://github.com/NVIDIA/TensorRT-LLM/pull/15919) |
| `examples/configs/curated/deepseek-v4-pro-throughput.yaml` | [#15919](https://github.com/NVIDIA/TensorRT-LLM/pull/15919) |
| `examples/models/core/deepseek_v4/CONFIDENCE_REPRODUCTION.md` | 未匹配到收录的 PR |
| `examples/models/core/deepseek_v4/README.md` | [#15414](https://github.com/NVIDIA/TensorRT-LLM/pull/15414), [#16940](https://github.com/NVIDIA/TensorRT-LLM/pull/16940) |
| `examples/models/core/deepseek_v4/dspark_artifacts/calibration.json` | 未匹配到收录的 PR |
| `examples/models/core/deepseek_v4/dspark_artifacts/costs-b300-dep8.json` | 未匹配到收录的 PR |
| `examples/models/core/deepseek_v4/dspark_artifacts/costs-b300-tep8.json` | 未匹配到收录的 PR |
| `examples/models/core/deepseek_v4/dspark_benchmark/analyze.py` | 未匹配到收录的 PR |
| `examples/models/core/deepseek_v4/dspark_benchmark/build_datasets.py` | 未匹配到收录的 PR |
| `examples/models/core/deepseek_v4/dspark_benchmark/datasets_manifest.json` | 未匹配到收录的 PR |
| `examples/models/core/deepseek_v4/dspark_benchmark/make_configs.py` | 未匹配到收录的 PR |
| `examples/models/core/deepseek_v4/dspark_benchmark/run_benchmark.sh` | 未匹配到收录的 PR |
| `examples/models/core/deepseek_v4/dspark_benchmark/sampler.yaml` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` | [#18723](https://github.com/NVIDIA/TensorRT-LLM/pull/18723), [#19305](https://github.com/NVIDIA/TensorRT-LLM/pull/19305), [#19502](https://github.com/NVIDIA/TensorRT-LLM/pull/19502), [#20119](https://github.com/NVIDIA/TensorRT-LLM/pull/20119), [#21350](https://github.com/NVIDIA/TensorRT-LLM/pull/21350), [#23537](https://github.com/NVIDIA/TensorRT-LLM/pull/23537) |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` | [#18723](https://github.com/NVIDIA/TensorRT-LLM/pull/18723), [#19213](https://github.com/NVIDIA/TensorRT-LLM/pull/19213), [#19305](https://github.com/NVIDIA/TensorRT-LLM/pull/19305), [#19502](https://github.com/NVIDIA/TensorRT-LLM/pull/19502), [#21350](https://github.com/NVIDIA/TensorRT-LLM/pull/21350) |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py` | [#18723](https://github.com/NVIDIA/TensorRT-LLM/pull/18723), [#19305](https://github.com/NVIDIA/TensorRT-LLM/pull/19305), [#21350](https://github.com/NVIDIA/TensorRT-LLM/pull/21350) |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/flash_mla.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/flashinfer.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/footer_scale_kv.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/indexer.py` | [#19184](https://github.com/NVIDIA/TensorRT-LLM/pull/19184) |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py` | [#18723](https://github.com/NVIDIA/TensorRT-LLM/pull/18723), [#19502](https://github.com/NVIDIA/TensorRT-LLM/pull/19502), [#21350](https://github.com/NVIDIA/TensorRT-LLM/pull/21350) |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` | [#18723](https://github.com/NVIDIA/TensorRT-LLM/pull/18723), [#19502](https://github.com/NVIDIA/TensorRT-LLM/pull/19502), [#20209](https://github.com/NVIDIA/TensorRT-LLM/pull/20209), [#21319](https://github.com/NVIDIA/TensorRT-LLM/pull/21319), [#21350](https://github.com/NVIDIA/TensorRT-LLM/pull/21350) |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` | [#19139](https://github.com/NVIDIA/TensorRT-LLM/pull/19139), [#19961](https://github.com/NVIDIA/TensorRT-LLM/pull/19961), [#21438](https://github.com/NVIDIA/TensorRT-LLM/pull/21438), [#22367](https://github.com/NVIDIA/TensorRT-LLM/pull/22367) |
| `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/params.py` | [#19502](https://github.com/NVIDIA/TensorRT-LLM/pull/19502), [#21350](https://github.com/NVIDIA/TensorRT-LLM/pull/21350) |
| `tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk/prefill/policy_dsv4.py` | [#21892](https://github.com/NVIDIA/TensorRT-LLM/pull/21892) |
| `tensorrt_llm/_torch/attention/kernels/rubin/dsv4_qb_fusion/__init__.py` | [#19275](https://github.com/NVIDIA/TensorRT-LLM/pull/19275) |
| `tensorrt_llm/_torch/attention/kernels/rubin/dsv4_qb_fusion/clc_tile_scheduler.py` | [#19275](https://github.com/NVIDIA/TensorRT-LLM/pull/19275) |
| `tensorrt_llm/_torch/attention/kernels/rubin/dsv4_qb_fusion/kernel.py` | [#19275](https://github.com/NVIDIA/TensorRT-LLM/pull/19275) |
| `tensorrt_llm/_torch/configs/deepseek_v41.py` | [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727), [#21438](https://github.com/NVIDIA/TensorRT-LLM/pull/21438), [#22414](https://github.com/NVIDIA/TensorRT-LLM/pull/22414), [#22866](https://github.com/NVIDIA/TensorRT-LLM/pull/22866), [#23779](https://github.com/NVIDIA/TensorRT-LLM/pull/23779) |
| `tensorrt_llm/_torch/configs/deepseekv4.py` | [#15414](https://github.com/NVIDIA/TensorRT-LLM/pull/15414) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/a2a_experts.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/common.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/csrc/CMakeLists.txt` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/engram_hash.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629), [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.h` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouterOp.cpp` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/fake_ops.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/__init__.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/__init__.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188), [#24298](https://github.com/NVIDIA/TensorRT-LLM/pull/24298) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/shared_decode.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629), [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/moe_weights.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_fa2_attention.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629), [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/gemm/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/gemm/mxfp8_linear.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/__init__.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/cutlass_w4a8_mxfp4_moe.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/dsv4_gate_route.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/moe_decode.py` | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/shared_expert_fp8_1x128.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/weights.py` | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/__init__.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/cp_plan.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/weights.py` | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/__init__.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/__init__.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/weights.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| ... | 352 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f)（2026-12-26）
- git 追溯 PR 数: 101
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 101
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-06-17 | [#15390](https://github.com/NVIDIA/TensorRT-LLM/pull/15390) | merged | [None][perf] DSv4 prep: attention fusion custom ops | `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu`, `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp`, `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h` |
| 2026-06-24 | [#15379](https://github.com/NVIDIA/TensorRT-LLM/pull/15379) | merged | [None][feat] DSv4 prep: compressor and mHC primitives | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_kernel.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_tf32.py`, `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/__init__.py` |
| 2026-06-25 | [#15394](https://github.com/NVIDIA/TensorRT-LLM/pull/15394) | merged | [None][feat] DSv4: sparse cache manager adapter | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/cache_manager.py` |
| 2026-06-27 | [#15409](https://github.com/NVIDIA/TensorRT-LLM/pull/15409) | merged | [None][feat] DSv4: sparse MLA attention backend | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_indices_transform.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` |
| 2026-06-28 | [#15414](https://github.com/NVIDIA/TensorRT-LLM/pull/15414) | merged | [None][feat] DSv4: model, tokenizer, and integration coverage | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `examples/models/core/deepseek_v4/README.md`, `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` |
| 2026-07-03 | [#15633](https://github.com/NVIDIA/TensorRT-LLM/pull/15633) | merged | [None][feat] DSv4 follow-up: runtime KV and cache foundations | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` |
| 2026-07-06 | [#15717](https://github.com/NVIDIA/TensorRT-LLM/pull/15717) | merged | [None][perf] DSv4 follow-up: sparse attention and model defaults | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_fp4_indexer.py`, `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` |
| 2026-07-08 | [#16036](https://github.com/NVIDIA/TensorRT-LLM/pull/16036) | merged | [None][opt] Dsv4-Pro attn kernel epilogue fuse RopeQuant (#14947) | `cpp/tensorrt_llm/common/attentionOp.cpp`, `cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/fused_multihead_attention_common.h`, `cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp` |
| 2026-07-09 | [#15710](https://github.com/NVIDIA/TensorRT-LLM/pull/15710) | merged | [None][test] DSv4 PR-6 coverage and import safety | `tests/integration/defs/examples/test_deepseek_v4_pro.py`, `tensorrt_llm/_torch/attention_backend/flashinfer.py`, `tensorrt_llm/_torch/cuda_tile_utils.py` |
| 2026-07-09 | [#16028](https://github.com/NVIDIA/TensorRT-LLM/pull/16028) | merged | [None][perf] Port remaining DeepSeek V4 optimizations to main | `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu`, `cpp/tensorrt_llm/thop/deepseekV4BlockTableOp.cpp`, `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.h` |
| 2026-07-16 | [#15919](https://github.com/NVIDIA/TensorRT-LLM/pull/15919) | merged | [None][feat] Add DeepSeek-V4-Pro curated configs | `examples/configs/curated/deepseek-v4-pro-latency.yaml`, `examples/configs/curated/deepseek-v4-pro-throughput.yaml` |
| 2026-07-17 | [#16539](https://github.com/NVIDIA/TensorRT-LLM/pull/16539) | merged | [None][doc] Add DeepSeek-V4 optimization tech blog | `docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md` |
| 2026-07-20 | [#16466](https://github.com/NVIDIA/TensorRT-LLM/pull/16466) | merged | [None][fix] Fix DeepSeek V4 KV cache warmup handling and serveral other issues | `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py` |
| 2026-07-20 | [#16540](https://github.com/NVIDIA/TensorRT-LLM/pull/16540) | merged | [None][test] Add DeepSeek-V4-Pro perf sanity cases on GB300 | `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con4301_ctx12_dep4_gen1_dep8_eplb384_mtp1_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` |
| 2026-07-21 | [#16611](https://github.com/NVIDIA/TensorRT-LLM/pull/16611) | merged | [None][test] Add deepseek v4 pro cases on the qa side | `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con1229_ctx7_dep4_gen1_dep8_eplb384_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx8_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con2_ctx1_dep4_gen5_tep4_eplb0_mtp3_ccb-NIXL.yaml` |
| 2026-07-23 | [#16433](https://github.com/NVIDIA/TensorRT-LLM/pull/16433) | merged | [None][fix] Load DeepSeek V4 mixed-precision NVFP4 checkpoints | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` |
| 2026-07-24 | [#16734](https://github.com/NVIDIA/TensorRT-LLM/pull/16734) | merged | [None][perf] Avoid implicit device-scalar syncs in DeepSeek-V4 ctx sparse metadata | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py` |
| 2026-07-28 | [#16881](https://github.com/NVIDIA/TensorRT-LLM/pull/16881) | merged | [https://nvbugs/6479863][fix] Use scalar SwiGLU limit for DeepSeek V4 FP8 MoE | `tensorrt_llm/_torch/models/modeling_deepseekv4.py` |
| 2026-08-18 | [#17273](https://github.com/NVIDIA/TensorRT-LLM/pull/17273) | merged | [TRTLLM-14597][perf] Fuse the DSv4 MLA prologue: kv_a_layernorm, q_nope FP8 quant and Q RoPE | `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`, `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu`, `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` |
| 2026-08-24 | [#16224](https://github.com/NVIDIA/TensorRT-LLM/pull/16224) | merged | [None][feat] Enable DeepSeek-V4 and DSA (DeepSeek-V3.2/GLM) serving on SM120 via FlashInfer sparse-MLA | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` |
| 2026-08-27 | [#18185](https://github.com/NVIDIA/TensorRT-LLM/pull/18185) | merged | [https://nvbugs/6644226][fix] Reduce DeepSeek V4 EPLB loading memory | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` |
| 2026-08-28 | [#16940](https://github.com/NVIDIA/TensorRT-LLM/pull/16940) | merged | [TRTLLM-14116][feat] Add DeepSeek-V4 Hopper support | `examples/models/core/deepseek_v4/README.md`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` |
| 2026-08-28 | [#17137](https://github.com/NVIDIA/TensorRT-LLM/pull/17137) | merged | [https://nvbugs/6480621][test] Revert to 60-second KV transfer timeout for GB300 DeepSeek V4 Pro disaggregated perf-sanity | `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` |
| 2026-08-28 | [#18306](https://github.com/NVIDIA/TensorRT-LLM/pull/18306) | merged | [https://nvbugs/6670227][fix] Drop redundant min_tokens from DSv4-Pro token-boundary smoke | `tests/integration/defs/examples/test_deepseek_v4_pro.py` |
| 2026-08-30 | [#18183](https://github.com/NVIDIA/TensorRT-LLM/pull/18183) | merged | [None][chore] Update trtllm-gen FMHA kernels and cubins | `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst`, `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ32Kv128StaticSwapsAbForGen.cubin.tar.zst`, `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ8Kv128StaticSwapsAbForGen.cubin.tar.zst` |
| 2026-08-31 | [#18298](https://github.com/NVIDIA/TensorRT-LLM/pull/18298) | merged | [None][test] Add AgentX DeepSeek-V4-Pro-DSpark perf-sanity lanes on GB300 | `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` |
| 2026-09-05 | [#18633](https://github.com/NVIDIA/TensorRT-LLM/pull/18633) | merged | [None][test] Add the 40-GPU AgentX DeepSeek-V4-Pro-DSpark case to post-merge and switch both cases to the NVFP4 checkpoint | `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` |
| 2026-09-16 | [#18723](https://github.com/NVIDIA/TensorRT-LLM/pull/18723) | merged | [None][feat] Enable NVFP4 KV for DSV4 | `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py` |
| 2026-09-16 | [#18783](https://github.com/NVIDIA/TensorRT-LLM/pull/18783) | merged | [None][feat] Add DeepSeek-V4 support to NVFP4 cold-page KV Cache Compression | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tensorrt_llm/_torch/kv_cache_compression/quantization_for_cold_page/nvfp4_quantization.py`, `cpp/tensorrt_llm/kernels/nvfp4ColdPageKernels.cu` |
| 2026-09-16 | [#19139](https://github.com/NVIDIA/TensorRT-LLM/pull/19139) | merged | [None][fix] Complete DeepSeek-V4 Rubin BF16 dispatch and optimize MLA KV expansion | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` |
| 2026-09-16 | [#19025](https://github.com/NVIDIA/TensorRT-LLM/pull/19025) | merged | [https://nvbugs/6555619][fix] Dispatch DeepSeek-V4 FMHA epilogue-fusion kernels on SM107 | `cpp/tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest.cpp` |
| 2026-09-19 | [#19184](https://github.com/NVIDIA/TensorRT-LLM/pull/19184) | merged | [None][feat] Rubin kernels & attention: DSV4/DSA, CuteDSL GEMM | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/indexer.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` |
| 2026-09-22 | [#19305](https://github.com/NVIDIA/TensorRT-LLM/pull/19305) | merged | [None][feat] NVFP4 MLA residual switch for DeepSeek-V4 | `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` |
| 2026-09-22 | [#19424](https://github.com/NVIDIA/TensorRT-LLM/pull/19424) | merged | [None][test] Disable ctx overlap scheduler for deepseek-v4-pro con8 disagg config | `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml` |
| 2026-10-01 | [#19502](https://github.com/NVIDIA/TensorRT-LLM/pull/19502) | merged | [TRTLLM-16283][feat] Prepare DeepSeek V4 attention for sparse KV offload | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_kernels.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py` |
| 2026-10-06 | [#19213](https://github.com/NVIDIA/TensorRT-LLM/pull/19213) | merged | [None][fix] Scope KVCM warmup capacity constraints to DeepSeek V4 | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` |
| 2026-10-11 | [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727) | merged | [TRTLLM-16621][feat] Support DeepSeek-V4.1-Flash | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` |
| 2026-10-12 | [#20054](https://github.com/NVIDIA/TensorRT-LLM/pull/20054) | merged | [None][chore] Update trtllm-gen FMHA artifacts | `cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp`, `cpp/tensorrt_llm/common/attentionOp.cpp`, `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCausalP32VarSeqQ256Kv128PersistentContext.cubin.tar.zst` |
| 2026-10-15 | [#20191](https://github.com/NVIDIA/TensorRT-LLM/pull/20191) | merged | [TRTLLM-16460][fix] deepseek_v4 tokenizer: do not deep-copy the OpenAI server's pending media loads | `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`, `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` |
| 2026-10-15 | [#20233](https://github.com/NVIDIA/TensorRT-LLM/pull/20233) | merged | [https://nvbugs/6919428][fix] Keep DeepSeek-V4 TP decode all-reduces off NCCL | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` |
| 2026-10-20 | [#19275](https://github.com/NVIDIA/TensorRT-LLM/pull/19275) | merged | [TRTLLM-14558][chore] Split cute_dsl_kernels/ into the domain kernel trees and consolidate the thop unit tests | `tensorrt_llm/_torch/kernels/__init__.py`, `tensorrt_llm/_torch/moe/kernels/__init__.py`, `tensorrt_llm/_torch/visual_gen/kernels/__init__.py` |
| 2026-10-22 | [#20680](https://github.com/NVIDIA/TensorRT-LLM/pull/20680) | merged | [None][test] Add Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash and GLM-5.3-Flash perf-sanity cases; reset perf-sanity timeouts | `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` |
| 2026-10-23 | [#20119](https://github.com/NVIDIA/TensorRT-LLM/pull/20119) | merged | [https://nvbugs/6796296][fix] Pad DSv4 NVFP4 compressed FP8 scratch by one FMHA KV tile | `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` |
| 2026-10-24 | [#19961](https://github.com/NVIDIA/TensorRT-LLM/pull/19961) | merged | [None][feat] DeepSeek V4 / DSpark optimizations on Rubin | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_q_b_fusion.py` |
| 2026-10-26 | [#20209](https://github.com/NVIDIA/TensorRT-LLM/pull/20209) | merged | [None][feat] Add the PrimTS native sparse MLA FMHA for DeepSeek-V4 generation and enable it by default on SM100 | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py`, `tensorrt_llm/_torch/attention/backends/prims_ts/q_token_kv_block_sparse_metadata.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` |
| 2026-10-27 | [#21051](https://github.com/NVIDIA/TensorRT-LLM/pull/21051) | merged | [None][fix] DeepSeek renderers: tools join the leading system message; V4.1 renders developer as system | `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` |
| 2026-10-28 | [#21080](https://github.com/NVIDIA/TensorRT-LLM/pull/21080) | merged | [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases | `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` |
| 2026-10-30 | [#21053](https://github.com/NVIDIA/TensorRT-LLM/pull/21053) | merged | [None][fix] Responses: a reasoning object turns thinking on; DeepSeek-V4.1 takes OpenAI effort levels | `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` |
| 2026-10-30 | [#21104](https://github.com/NVIDIA/TensorRT-LLM/pull/21104) | merged | [None][fix] DeepSeek-V4.1: namespaced Responses tools and calls in the checkpoint's form | `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` |
| 2026-10-30 | [#20769](https://github.com/NVIDIA/TensorRT-LLM/pull/20769) | merged | [None][fix] Run DeepSeek-V4.1-Flash on SM120 | `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`, `tensorrt_llm/_torch/modules/linear.py`, `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` |
| 2026-11-04 | [#21063](https://github.com/NVIDIA/TensorRT-LLM/pull/21063) | merged | [None][test] Add coverage for DeepseekV41ForConditionalGeneration | `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` |
| 2026-11-05 | [#21319](https://github.com/NVIDIA/TensorRT-LLM/pull/21319) | merged | [https://nvbugs/6993575][fix] Remove the DeepSeek-V4 metadata recompile and nondeterministic mHC split-K | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py`, `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/metadata.py` |
| 2026-11-11 | [#21350](https://github.com/NVIDIA/TensorRT-LLM/pull/21350) | merged | [TRTLLM-16288][feat] Integrate sparse KV offload for DeepSeek-V4 Flash and GLM5.2 on KVCM2 | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py`, `tests/unittest/_torch/attention/sparse/dsa/test_dsa_offload_cache_manager.py` |
| 2026-11-11 | [#21892](https://github.com/NVIDIA/TensorRT-LLM/pull/21892) | merged | [None][feat] Fused DSA prefill indexer + exact top-k (throwaway top-k) on SM100/SM103 | `tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk/prefill/policy_dsv4.py` |
| 2026-11-14 | [#21438](https://github.com/NVIDIA/TensorRT-LLM/pull/21438) | merged | [TRTLLM-16622][feat] DeepSeek-V4.1: Perf optimizations for DS-V4.1-Flash-NVFP4 | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` |
| 2026-11-18 | [#22414](https://github.com/NVIDIA/TensorRT-LLM/pull/22414) | merged | [TRTLLM-16622][feat] DeepSeek-V4.1: MXFP4 Engram tables | `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-11-18 | [#22360](https://github.com/NVIDIA/TensorRT-LLM/pull/22360) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: mHC split boundaries and coefficient kernels for decode batches | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-18 | [#22359](https://github.com/NVIDIA/TensorRT-LLM/pull/22359) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: small-M FP8/MXFP8 GEMM with BF16 weight conversion, swapped operands, packed index queries and SwiGLU output | `tensorrt_llm/_torch/models/modeling_deepseekv4.py` |
| 2026-11-18 | [#22364](https://github.com/NVIDIA/TensorRT-LLM/pull/22364) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: Engram decode hashes and history scatter in one launch, pair gathers and a prologue fork | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-11-19 | [#22358](https://github.com/NVIDIA/TensorRT-LLM/pull/22358) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: SM107 MXFP8 prefill GEMM, CSA2 projections and self-sampling GVR decode | `tensorrt_llm/_torch/models/modeling_deepseekv4.py` |
| 2026-11-20 | [#22355](https://github.com/NVIDIA/TensorRT-LLM/pull/22355) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: cheaper executor, scheduler and sampler host work per step | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-11-21 | [#22363](https://github.com/NVIDIA/TensorRT-LLM/pull/22363) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: MoE decode at attention TP with FC1-only TRTLLM-Gen runs, a CuTe DSL FC2, one-cluster routing and dynamic EP | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py` |
| 2026-11-23 | [#22352](https://github.com/NVIDIA/TensorRT-LLM/pull/22352) | merged | [TRTLLM-16622][feat] DeepSeek-V4.1: restore earlier encoder checkpoints without shortening prefix reuse (KVCacheManagerV2 OPTIONAL endpoints) | `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-11-26 | [#22370](https://github.com/NVIDIA/TensorRT-LLM/pull/22370) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: steady decode-step prepare, row-bounded CSA2 page tables and cross-rank tactic merge | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-26 | [#22694](https://github.com/NVIDIA/TensorRT-LLM/pull/22694) | merged | [None][perf] Enable qualified SM107 DeepSeek-V4.1 decode paths | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-11-27 | [#22367](https://github.com/NVIDIA/TensorRT-LLM/pull/22367) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: mHC all-reduce boundaries | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` |
| 2026-12-01 | [#22368](https://github.com/NVIDIA/TensorRT-LLM/pull/22368) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: CSA2 small-M decode with keys-as-M direct decode, rotated-back output and projection prefetch | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-02 | [#22866](https://github.com/NVIDIA/TensorRT-LLM/pull/22866) | merged | [None][feat] BREAKING: Support V4.1 CTX DSpark with unified draft KV | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` |
| 2026-12-03 | [#22099](https://github.com/NVIDIA/TensorRT-LLM/pull/22099) | merged | [None][perf] MegaMoE CuteDSL integration: one-kernel decode staging, padding rows dropped, EPLB allreduce wait, autotune candidates | `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` |
| 2026-12-04 | [#23127](https://github.com/NVIDIA/TensorRT-LLM/pull/23127) | merged | [None][test] Consolidate DeepSeek V4 speculative MLA dispatch coverage | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` |
| 2026-12-04 | [#22880](https://github.com/NVIDIA/TensorRT-LLM/pull/22880) | merged | [https://nvbugs/7144939][fix] DeepSeek-V4.1: compile row-count-specialized kernels during warmup | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-04 | [#23331](https://github.com/NVIDIA/TensorRT-LLM/pull/23331) | merged | [https://nvbugs/7194672][fix] Declare DeepseekV4ForCausalLM architecture in B200 DeepSeek-V4.1-Flash disagg perf config | `tests/scripts/perf/disaggregated/b200_deepseek-v41-flash-fp4_1k1k_con8_ctx1_dep4_gen1_dep4_eplb0_dspark5_ccb-NIXL.yaml` |
| 2026-12-04 | [#23345](https://github.com/NVIDIA/TensorRT-LLM/pull/23345) | merged | [https://nvbugs/7191154][docs] Clarify support for DS v4.1 Flash | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-07 | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) | merged | [TRTLLM-18168][feat] DeepSeek-V4.1: Flash NVFP4 modeling_v2 targets | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` |
| 2026-12-07 | [#22971](https://github.com/NVIDIA/TensorRT-LLM/pull/22971) | merged | [TRTLLM-18337][test] Add multi-node DeepSeek V4.1 Flash stress coverage | `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`, `tests/integration/defs/deepseek_v41_gsm8k.py` |
| 2026-12-07 | [#23184](https://github.com/NVIDIA/TensorRT-LLM/pull/23184) | merged | [None][perf] Blackwell MoE: add CuTe-DSL FusedRouterV4 with TMEM/PDL deadlock fix | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_fused_router_quant.py`, `tests/unittest/_torch/moe/test_dsv4_fused_router_quant.py` |
| 2026-12-09 | [#18345](https://github.com/NVIDIA/TensorRT-LLM/pull/18345) | merged | [None][fix] two silent DeepSeek-V4 defects: prompt handoff and withheld stream text | `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`, `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` |
| 2026-12-10 | [#23591](https://github.com/NVIDIA/TensorRT-LLM/pull/23591) | merged | [TRTLLM-18601][fix] Fix GB300 post-merge MPI root launch and _precision import in DeepSeek-V4.1 tests | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` |
| 2026-12-10 | [#23299](https://github.com/NVIDIA/TensorRT-LLM/pull/23299) | merged | [None][perf] Blackwell MoE: integrate SM103 Low-M tcgen05 FC1/FC2 kernels and M-way parallel Split-K route-quant | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/moe/test_dsv4_route_quant.py` |
| 2026-12-11 | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) | merged | [TRTLLM-18168][feat] DeepSeek-V4.1 modeling_v2: multimodal, bounded replay on generation, and default target | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` |
| 2026-12-11 | [#23732](https://github.com/NVIDIA/TensorRT-LLM/pull/23732) | merged | [None][test] Add DeepSeek-V4.1-Flash NVFP4 AgentX Pareto perf-sanity cases | `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7600_ctx7_dep2_gen1_dep32_eplb416_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con84_ctx1_dep2_gen4_tep8_eplb0_dspark5_ccb-NIXL.yaml` |
| 2026-12-12 | [#22100](https://github.com/NVIDIA/TensorRT-LLM/pull/22100) | merged | [None][feat] Adaptive EPLB: replicate hot experts and re-route tokens while decoding, with DSv4 + Kimi K3.1 on MegaMoE | `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`, `tests/unittest/_torch/moe/test_dsv4_route_quant.py` |
| 2026-12-12 | [#23629](https://github.com/NVIDIA/TensorRT-LLM/pull/23629) | merged | [None][feat] add modeling v2 support for dsv4.1 sm120 | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py` |
| 2026-12-14 | [#23778](https://github.com/NVIDIA/TensorRT-LLM/pull/23778) | merged | [None][chore] Compile DSv4 dynamic sparse MLA SwapsMmaAb FMHA kernels with NVRTC instead of cubins | `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py`, `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/kernelMetaInfo.h`, `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` |
| 2026-12-14 | [#23779](https://github.com/NVIDIA/TensorRT-LLM/pull/23779) | merged | [None][perf] DeepSeek-V4.1: use denser window-parameterized DecoderPassGraph buckets to reduce padding waste | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_prefill_bcg.py`, `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py` |
| 2026-12-14 | [#22659](https://github.com/NVIDIA/TensorRT-LLM/pull/22659) | merged | [None][feat] DeepSeek-V4.1: CSA2 PrimTS sparse MLA provider, default on SM100/SM103/SM107 | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_staged_context.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py` |
| 2026-12-14 | [#23819](https://github.com/NVIDIA/TensorRT-LLM/pull/23819) | merged | [https://nvbugs/7233094][fix] Remove redundant PDL exit barrier and launch_dependents in DSv4RouteNvfp4QuantKernel | `tests/unittest/_torch/moe/test_dsv4_route_quant.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` |
| 2026-12-16 | [#24000](https://github.com/NVIDIA/TensorRT-LLM/pull/24000) | merged | [https://nvbugs/7244940][fix] [https://nvbugs/7244933] Check cross-host peer memory before DeepSeek-V4.1 startup | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py` |
| 2026-12-17 | [#23510](https://github.com/NVIDIA/TensorRT-LLM/pull/23510) | merged | [None][feat] DeepSeek-V4/V4.1 RL support: deterministic mhc_pre_mapping and allow_partial_loading | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` |
| 2026-12-17 | [#23806](https://github.com/NVIDIA/TensorRT-LLM/pull/23806) | merged | [None][feat] DeepSeek-V4.1: add opt-in CEP2 modeling_v2 context target | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/test_modeling_v2_cep2_attention_cp.py` |
| 2026-12-17 | [#24188](https://github.com/NVIDIA/TensorRT-LLM/pull/24188) | merged | [None][perf] modeling_v2 deepseek_v41 sm_120: MoE decode ops at 1..128 rows | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/moe_decode.py` |
| 2026-12-18 | [#23935](https://github.com/NVIDIA/TensorRT-LLM/pull/23935) | merged | [None][fix] DeepSeek-V4.1: isolate Sinkhorn graph capture and bound indexer work | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_packed.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_decode.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-18 | [#24298](https://github.com/NVIDIA/TensorRT-LLM/pull/24298) | merged | [https://nvbugs/7265040][fix] Remove personal fork branch reference from DeepSeek V4.1 routed_decode.py header | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py` |
| 2026-12-19 | [#23537](https://github.com/NVIDIA/TensorRT-LLM/pull/23537) | merged | [https://nvbugs/7149686][fix] Reduce DeepSeek V4 mixed-step host overhead and release checkpoint page cache in trtllm-bench | `tensorrt_llm/_torch/attention/backends/sparse/csa2/backend.py`, `tests/unittest/_torch/attention/sparse/csa2/test_backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` |
| 2026-12-19 | [#24130](https://github.com/NVIDIA/TensorRT-LLM/pull/24130) | merged | [TRTLLM-18820][feat] Accept prompt_embeds on DeepSeek-V4 and Qwen4-Exp | `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` |
| 2026-12-19 | [#24155](https://github.com/NVIDIA/TensorRT-LLM/pull/24155) | merged | [None][test] Refactor model-specific MoE unit tests by functionality | `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/test_parallel_moe.py`, `tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py` |
| 2026-12-21 | [#24150](https://github.com/NVIDIA/TensorRT-LLM/pull/24150) | merged | [None][test] Trim DeepSeek-V4 and CSA2 KV transfer matrices to representative scenarios | `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` |
| 2026-12-21 | [#24212](https://github.com/NVIDIA/TensorRT-LLM/pull/24212) | merged | [None][test] Run the DeepSeek-V4.1 1017 export in L0 and warm the checkpoint each case loads | `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml` |
| 2026-12-21 | [#23818](https://github.com/NVIDIA/TensorRT-LLM/pull/23818) | merged | [None][perf] Extend SM103 CuTe CTA scoring, fix the FusedRouterV4 2-CTA deadlock and stage mHC folds with TMA | `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_fused_router_quant.py` |
| 2026-12-21 | [#24136](https://github.com/NVIDIA/TensorRT-LLM/pull/24136) | merged | [None][fix] Release DFlash arenas, DeepSeek-V4.1 pass graphs, H2D/staging caches, and Peft handles on teardown | `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` |
| 2026-12-22 | [#23337](https://github.com/NVIDIA/TensorRT-LLM/pull/23337) | merged | [https://nvbugs/7191571][fix] Initialize TRTLLM-Gen MoE route-map padding slots to -1 | `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py` |

## 逐 PR diff 审计卡

### PR #15390 - [None][perf] DSv4 prep: attention fusion custom ops

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15390
- 状态/时间: merged / 2026-06-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu`, `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h`, `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp`；关联提交 `5fe0a177d7d7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1286/-4，可读 patch 1373 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` added +158/-0 (158 lines); hunks: -0,0 +1,158；`cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` added +71/-0 (71 lines); hunks: -0,0 +1,71；`cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h` added +33/-0 (33 lines); hunks: -0,0 +1,33。
- 代码 diff 细节:
  - `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` added +158/-0 (158 lines); hunks: -0,0 +1,158
  - `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` added +71/-0 (71 lines); hunks: -0,0 +1,71
  - `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h` added +33/-0 (33 lines); hunks: -0,0 +1,33
- 关键代码摘录:

```diff
diff -- cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu
@@ -0,0 +1,158 @@
+/*
+ * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
+ * You may obtain a copy of the License at
diff -- cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp
@@ -0,0 +1,71 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h
@@ -0,0 +1,33 @@
```

- 提取文件（未人工审阅）:
  - runtime: `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` added +158/-0; `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` added +71/-0; `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h` added +33/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/custom_ops/test_deepseek_v4_q_norm.py`, `tests/unittest/_torch/custom_ops/test_fused_inv_rope_fp8_quant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15379 - [None][feat] DSv4 prep: compressor and mHC primitives

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15379
- 状态/时间: merged / 2026-06-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/attention/sparse/deepseek_v4/__init__.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_kernel.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_tf32.py`；关联提交 `29d08276dbe7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+12774/-1，可读 patch 10125 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_kernel.py` added +2710/-0 (2710 lines)；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_tf32.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _create_wkv_gate, _bf16_path, _fp32_reference, seed，涉及 `_create_wkv_gate, _bf16_path, _fp32_reference`；`tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2；`tensorrt_llm/_torch/modules/mhc/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_kernel.py` added +2710/-0 (2710 lines)
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_tf32.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _create_wkv_gate, _bf16_path, _fp32_reference, seed
  - `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
  - `tensorrt_llm/_torch/modules/mhc/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_tf32.py
@@ -0,0 +1,86 @@
+#!/usr/bin/env python3
+# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Tests for the BF16 GEMM path in the DeepSeek-V4 Compressor wkv_gate.
+The wkv_gate weight now matches the upstream V4 checkpoint dtype (bf16). The
+GEMM runs in that dtype and the compressor kernels consume bf16 kv_score input.
diff -- tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/__init__.py
@@ -0,0 +1,2 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
diff -- tensorrt_llm/_torch/modules/mhc/__init__.py
@@ -0,0 +1,2 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/__init__.py
@@ -0,0 +1,2 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_kernel.py` added +2710/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_tf32.py` added +86/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/__init__.py` added +2/-0
  - runtime: `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/__init__.py` added +2/-0; `tensorrt_llm/_torch/modules/mhc/__init__.py` added +2/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/sparse/deepseek_v4/__init__.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_kernel.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_tf32.py`, `tests/unittest/_torch/modules/test_mhc.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15394 - [None][feat] DSv4: sparse cache manager adapter

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15394
- 状态/时间: merged / 2026-06-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`；关联提交 `c7362be2bc6e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+4717/-15，可读 patch 2098 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` added +2694/-0 (2694 lines)；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` added +949/-0 (949 lines); hunks: -0,0 +1,949; symbols: test_cache_size_estimation_uses_model_attention_layer_count, FakeModelConfig, get_num_attention_layers, _view_fp8_as_uint8，涉及 `test_cache_size_estimation_uses_model_attention_layer_count, FakeModelConfig, get_num_attention_layers`；`tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/cache_manager.py` added +880/-0 (880 lines); hunks: -0,0 +1,880; symbols: _estimate_bytes_per_token, _get_attn_bytes_per_token, DeepseekV4CacheManager, __init__，涉及 `_estimate_bytes_per_token, _get_attn_bytes_per_token, DeepseekV4CacheManager`；`tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py` modified +111/-13 (124 lines); hunks: -1,21 +1,119; symbols: DeepseekV4AttentionType, is_overlap_compressor, is_sparse_layer, is_compress_layer，涉及 `DeepseekV4AttentionType, is_overlap_compressor, is_sparse_layer`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` added +2694/-0 (2694 lines)
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` added +949/-0 (949 lines); hunks: -0,0 +1,949; symbols: test_cache_size_estimation_uses_model_attention_layer_count, FakeModelConfig, get_num_attention_layers, _view_fp8_as_uint8
  - `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/cache_manager.py` added +880/-0 (880 lines); hunks: -0,0 +1,880; symbols: _estimate_bytes_per_token, _get_attn_bytes_per_token, DeepseekV4CacheManager, __init__
  - `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py` modified +111/-13 (124 lines); hunks: -1,21 +1,119; symbols: DeepseekV4AttentionType, is_overlap_compressor, is_sparse_layer, is_compress_layer
  - `tensorrt_llm/llmapi/llm_args.py` modified +48/-0 (48 lines); hunks: -792,6 +792,53 @@ def _value(name: str, default=None):; -2907,6 +2954,7 @@ def supports_backend(self, backend: str) -> bool:; symbols: _value, DeepSeekV4SparseAttentionConfig, validate_index_head_dim, normalize_compress_ratios
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py
@@ -0,0 +1,949 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/cache_manager.py
@@ -0,0 +1,880 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py
@@ -1,21 +1,119 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` added +2694/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` added +949/-0
  - runtime: `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/cache_manager.py` added +880/-0; `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py` modified +111/-13; `tensorrt_llm/llmapi/llm_args.py` modified +48/-0; `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/__init__.py` modified +17/-0; `tensorrt_llm/llmapi/__init__.py` modified +3/-1
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/api_stability/references/llm.yaml`, `tests/unittest/llmapi/test_llm_args.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15409 - [None][feat] DSv4: sparse MLA attention backend

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15409
- 状态/时间: merged / 2026-06-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_indices_transform.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py`；关联提交 `aaffa2f9fef3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+10416/-2277，可读 patch 7979 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` added +1664/-0 (1664 lines); hunks: -0,0 +1,1664; symbols: Scenario, RopeConfig, rotate_half, _rotate_k_pe_for_ctx，涉及 `Scenario, RopeConfig, rotate_half`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_indices_transform.py` added +555/-0 (555 lines); hunks: -0,0 +1,555; symbols: Scenario, _create_cache_manager, _local_to_physical_idx, _build_swa_indices，涉及 `Scenario, _create_cache_manager, _local_to_physical_idx`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` added +308/-0 (308 lines); hunks: -0,0 +1,308; symbols: calculate_reference_deepseek_v4_o_proj, test_deepseek_v4_o_proj，涉及 `calculate_reference_deepseek_v4_o_proj, test_deepseek_v4_o_proj`；`tensorrt_llm/_torch/attention_backend/sparse/dsa.py` modified +1029/-639 (1668 lines)。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` added +1664/-0 (1664 lines); hunks: -0,0 +1,1664; symbols: Scenario, RopeConfig, rotate_half, _rotate_k_pe_for_ctx
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_indices_transform.py` added +555/-0 (555 lines); hunks: -0,0 +1,555; symbols: Scenario, _create_cache_manager, _local_to_physical_idx, _build_swa_indices
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` added +308/-0 (308 lines); hunks: -0,0 +1,308; symbols: calculate_reference_deepseek_v4_o_proj, test_deepseek_v4_o_proj
  - `tensorrt_llm/_torch/attention_backend/sparse/dsa.py` modified +1029/-639 (1668 lines)
  - `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py` modified +1330/-0 (1330 lines); hunks: -13,7 +13,42; -117,3 +152,1298 @@ def get_token_bytes(; symbols: get_token_bytes, DeepSeekV4Params, DeepSeekV4MetadataParams, _sparse_config_value
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py
@@ -0,0 +1,1664 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_indices_transform.py
@@ -0,0 +1,555 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py
@@ -0,0 +1,308 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` added +1664/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_indices_transform.py` added +555/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` added +308/-0
  - runtime: `tensorrt_llm/_torch/attention_backend/sparse/dsa.py` modified +1029/-639; `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py` modified +1330/-0; `tensorrt_llm/_torch/modules/attention.py` modified +657/-210; `tensorrt_llm/_torch/attention_backend/sparse/kernel.py` modified +274/-0; `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/__init__.py` modified +17/-2
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/sparse/__init__.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_indices_transform.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15414 - [None][feat] DSv4: model, tokenizer, and integration coverage

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15414
- 状态/时间: merged / 2026-06-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/models/core/deepseek_v4/README.md`, `tensorrt_llm/_torch/configs/deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/serve/tool_parser/deepseekv4_parser.py`, `tensorrt_llm/tokenizer/deepseek_v4/__init__.py` 等 8 个文件；关联提交 `6f7c57c6c297`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 46 个文件，+7618/-73，可读 patch 5730 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` added +2587/-0 (2587 lines)；`examples/models/core/deepseek_v4/README.md` added +488/-0 (488 lines); hunks: -0,0 +1,488; symbols: main，涉及 `main`；`tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` added +457/-0 (457 lines); hunks: -0,0 +1,457; symbols: _message_content_to_text, _to_json, _tools_from_openai_format, _tool_calls_from_openai_format，涉及 `_message_content_to_text, _to_json, _tools_from_openai_format`；`tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` added +449/-0 (449 lines); hunks: -0,0 +1,449; symbols: _DummyTokenizer, encode, test_deepseek_v4_chat_template_matches_reference_single_user_prompt, test_deepseek_v4_chat_template_tokenize_uses_rendered_prompt，涉及 `_DummyTokenizer, encode, test_deepseek_v4_chat_template_matches_reference_single_user_prompt`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` added +2587/-0 (2587 lines)
  - `examples/models/core/deepseek_v4/README.md` added +488/-0 (488 lines); hunks: -0,0 +1,488; symbols: main
  - `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` added +457/-0 (457 lines); hunks: -0,0 +1,457; symbols: _message_content_to_text, _to_json, _tools_from_openai_format, _tool_calls_from_openai_format
  - `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` added +449/-0 (449 lines); hunks: -0,0 +1,449; symbols: _DummyTokenizer, encode, test_deepseek_v4_chat_template_matches_reference_single_user_prompt, test_deepseek_v4_chat_template_tokenize_uses_rendered_prompt
  - `tensorrt_llm/_torch/configs/deepseekv4.py` added +178/-0 (178 lines); hunks: -0,0 +1,178; symbols: DeepseekV4Config, __init__
- 关键代码摘录:

```diff
diff -- examples/models/core/deepseek_v4/README.md
@@ -0,0 +1,488 @@
+# DeepSeek-V4
+This guide walks you through the examples to run DeepSeek-V4 models using NVIDIA TensorRT LLM with
+the PyTorch backend.
+DeepSeek-V4 uses the `DeepseekV4ForCausalLM` architecture in TensorRT LLM. Compared with
+DeepSeek-V3/R1/V3.2, it has a separate model implementation and sparse attention path. Use the
+commands in this guide as starting points and tune the parallelism and memory settings for your
diff -- tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py
@@ -0,0 +1,457 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/llmapi/test_deepseek_v4_tokenizer.py
@@ -0,0 +1,449 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` added +2587/-0; `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` added +457/-0; `tensorrt_llm/_torch/configs/deepseekv4.py` added +178/-0; `tensorrt_llm/serve/tool_parser/deepseekv4_parser.py` added +25/-0; `tensorrt_llm/tokenizer/deepseek_v4/__init__.py` added +18/-0; `tensorrt_llm/_torch/configs/__init__.py` modified +3/-1
  - docs: `examples/models/core/deepseek_v4/README.md` added +488/-0
  - tests: `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` added +449/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/defs/conftest.py`, `tests/integration/test_lists/test-db/l0_b200.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15633 - [None][feat] DSv4 follow-up: runtime KV and cache foundations

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15633
- 状态/时间: merged / 2026-07-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_indices_transform.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` 等 7 个文件；关联提交 `0b65e4fd52f1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 73 个文件，+6284/-1247，可读 patch 10706 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +7/-1 (8 lines); hunks: -2453,7 +2453,13 @@ def forward(; symbols: forward, DeepseekV4ForCausalLM, get_model_defaults, __init__，涉及 `forward, DeepseekV4ForCausalLM, get_model_defaults`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +1065/-46 (1111 lines); hunks: -22,15 +22,26; -45,6 +56,7 @@ class FakeModelConfig:; symbols: FakeModelConfig, get_num_attention_layers, test_quota_from_max_tokens_models_context_swa_scratch, test_needed_resource_uses_context_swa_scratch_slope，涉及 `FakeModelConfig, get_num_attention_layers, test_quota_from_max_tokens_models_context_swa_scratch`；`tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` added +963/-0 (963 lines); hunks: -0,0 +1,963; symbols: ThreadSafeDistributed, __init__, tp_size, pp_size，涉及 `ThreadSafeDistributed, __init__, tp_size`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +87/-15 (102 lines); hunks: -36,7 +36,9; -88,7 +90,9 @@ def __init__(; symbols: __init__, _create_deepseek_v4_cache_manager, normalize_is_prefill，涉及 `__init__, _create_deepseek_v4_cache_manager, normalize_is_prefill`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +7/-1 (8 lines); hunks: -2453,7 +2453,13 @@ def forward(; symbols: forward, DeepseekV4ForCausalLM, get_model_defaults, __init__
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +1065/-46 (1111 lines); hunks: -22,15 +22,26; -45,6 +56,7 @@ class FakeModelConfig:; symbols: FakeModelConfig, get_num_attention_layers, test_quota_from_max_tokens_models_context_swa_scratch, test_needed_resource_uses_context_swa_scratch_slope
  - `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` added +963/-0 (963 lines); hunks: -0,0 +1,963; symbols: ThreadSafeDistributed, __init__, tp_size, pp_size
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +87/-15 (102 lines); hunks: -36,7 +36,9; -88,7 +90,9 @@ def __init__(; symbols: __init__, _create_deepseek_v4_cache_manager, normalize_is_prefill
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +33/-8 (41 lines); hunks: -148,13 +148,19 @@ def test_deepseek_v4_fused_hc_default_enabled(monkeypatch):; -733,6 +739,7 @@ def test_deepseek_v4_sanity():; symbols: test_deepseek_v4_fused_hc_default_enabled, test_deepseek_v4_model_defaults_keep_tokens_per_block, test_deepseek_v4_model_defaults, LlmArgs
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -2453,7 +2453,13 @@ def forward(
-        return {"kv_cache_config": {"tokens_per_block": 128}}
+        return {
+            "kv_cache_config": {
+                "tokens_per_block": 128,
+                "use_kv_cache_manager_v2": True,
+                "enable_swa_scratch_reuse": True,
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py
@@ -22,15 +22,26 @@
+    DEEPSEEK_V4_SLIDING_ATTENTION,
+    compress_ratio_has_attention,
-from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
+from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
+from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
+from tensorrt_llm._torch.disaggregation.resource.kv_extractor import (
diff -- tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py
@@ -0,0 +1,963 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +7/-1
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +1065/-46; `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` added +963/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +87/-15; `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +33/-8; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` modified +13/-1; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_indices_transform.py` modified +1/-0
- 验证与风险: diff 自带测试面 `cpp/tests/unit_tests/executor/executorConfigTest.cpp`, `examples/disaggregated/slurm/cache_transceiver_test/run_cache_transceiver_test.py`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15717 - [None][perf] DSv4 follow-up: sparse attention and model defaults

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15717
- 状态/时间: merged / 2026-07-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu`, `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h`, `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` 等 8 个文件；关联提交 `496acab85c47`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+2699/-713，可读 patch 4508 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_fp4_indexer.py` added +129/-0 (129 lines); hunks: -0,0 +1,129; symbols: _disable_runtime_sm_validation, test_indexer_k_dtype_default_is_fp4, test_indexer_k_dtype_accepts_fp4, test_indexer_k_dtype_rejects_non_128_head_dim，涉及 `_disable_runtime_sm_validation, test_indexer_k_dtype_default_is_fp4, test_indexer_k_dtype_accepts_fp4`；`cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` modified +116/-0 (116 lines); hunks: -20,6 +20,7; -133,6 +134,100 @@ void dispatchDeepseekV4QNorm(；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +54/-21 (75 lines); hunks: -272,7 +272,6 @@ class TestDeepseekV4CacheManager:; -509,15 +508,16 @@ def _create_random_cache(; symbols: TestDeepseekV4CacheManager, _create_random_cache, _split_blockwise_buffer, _indexer_cache_layout，涉及 `TestDeepseekV4CacheManager, _create_random_cache, _split_blockwise_buffer`；`cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` modified +67/-0 (67 lines); hunks: -56,16 +56,83 @@ torch::Tensor deepseekV4QNorm(torch::Tensor q, int64_t numHe...。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_fp4_indexer.py` added +129/-0 (129 lines); hunks: -0,0 +1,129; symbols: _disable_runtime_sm_validation, test_indexer_k_dtype_default_is_fp4, test_indexer_k_dtype_accepts_fp4, test_indexer_k_dtype_rejects_non_128_head_dim
  - `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` modified +116/-0 (116 lines); hunks: -20,6 +20,7; -133,6 +134,100 @@ void dispatchDeepseekV4QNorm(
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +54/-21 (75 lines); hunks: -272,7 +272,6 @@ class TestDeepseekV4CacheManager:; -509,15 +508,16 @@ def _create_random_cache(; symbols: TestDeepseekV4CacheManager, _create_random_cache, _split_blockwise_buffer, _indexer_cache_layout
  - `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` modified +67/-0 (67 lines); hunks: -56,16 +56,83 @@ torch::Tensor deepseekV4QNorm(torch::Tensor q, int64_t numHe...
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +44/-0 (44 lines); hunks: -636,6 +636,50 @@ def test_deepseek_v4_sparse_ratios_prefer_checkpoint_defaul...; symbols: test_deepseek_v4_sparse_ratios_prefer_checkpoint_defaults, test_deepseek_v4_model_config_defaults_to_fp4_indexer, test_deepseek_v4_model_config_defaults_to_fp8_before_blackwell, test_deepseek_v4_sparse_ratios_keep_checkpoint_length_without_mtp
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_fp4_indexer.py
@@ -0,0 +1,129 @@
+# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu
@@ -20,6 +20,7 @@
+#include <cuda_fp8.h>
@@ -133,6 +134,100 @@ void dispatchDeepseekV4QNorm(
+// Fused q-norm + FP8 quant of nope segment. Row layout [nope|rope]; writes FP8
+// nope (scaled by inv_rms * quant_scale_qkv) to `quant_q_nope` with per-row
+// stride `quantQNopeRowStrideBytes`, and bf16/fp16 rope to `q_pe_out`.
+// Requires kHeadDim==512, kNopeDim==448, kRopeDim==64 so each lane's
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py
@@ -272,7 +272,6 @@ class TestDeepseekV4CacheManager:
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_fp4_indexer.py` added +129/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +54/-21; `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +44/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` modified +35/-5; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +5/-0
  - runtime: `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` modified +116/-0; `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` modified +67/-0; `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h` modified +17/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16036 - [None][opt] Dsv4-Pro attn kernel epilogue fuse RopeQuant (#14947)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16036
- 状态/时间: merged / 2026-07-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/trtllmGen_fmha_export/Dsv4Constants.h`；关联提交 `3892f2048ade`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3000 个文件，+6309/-5475，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `cpp/tensorrt_llm/common/attentionOp.cpp` modified +23/-1 (24 lines)；`cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/fused_multihead_attention_common.h` modified +17/-1 (18 lines)；`cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp` modified +10/-3 (13 lines)；`cpp/tensorrt_llm/kernels/mlaKernels.h` modified +13/-0 (13 lines)。
- 代码 diff 细节:
  - `cpp/tensorrt_llm/common/attentionOp.cpp` modified +23/-1 (24 lines)
  - `cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/fused_multihead_attention_common.h` modified +17/-1 (18 lines)
  - `cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp` modified +10/-3 (13 lines)
  - `cpp/tensorrt_llm/kernels/mlaKernels.h` modified +13/-0 (13 lines)
  - `cpp/tensorrt_llm/common/attentionOp.h` modified +5/-3 (8 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `cpp/tensorrt_llm/common/attentionOp.cpp` modified +23/-1; `cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/fused_multihead_attention_common.h` modified +17/-1; `cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp` modified +10/-3; `cpp/tensorrt_llm/kernels/mlaKernels.h` modified +13/-0; `cpp/tensorrt_llm/common/attentionOp.h` modified +5/-3; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OE4m3H128PagedKvCausalP32VarSeqQ128Kv128PersistentContext.cubin.tar.zst` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `cpp/tensorrt_llm/common/attentionOp.cpp`, `cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/fused_multihead_attention_common.h`, `cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15710 - [None][test] DSv4 PR-6 coverage and import safety

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15710
- 状态/时间: merged / 2026-07-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/examples/test_deepseek_v4_pro.py`；关联提交 `7d600ecc1d23`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+520/-9，可读 patch 612 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/examples/test_deepseek_v4_pro.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: _deepseekv4_pro_agg_llm_kwargs, _get_llm_vocab_size, _make_token_id_prompt, _run_token_id_smoke_wave，涉及 `_deepseekv4_pro_agg_llm_kwargs, _get_llm_vocab_size, _make_token_id_prompt`；`tensorrt_llm/_torch/attention_backend/flashinfer.py` modified +6/-3 (9 lines); hunks: -34,9 +34,12；`tensorrt_llm/_torch/cuda_tile_utils.py` modified +7/-1 (8 lines); hunks: -50,7 +50,13 @@ def ceil_div(a, b):; symbols: ceil_div，涉及 `ceil_div`；`tensorrt_llm/runtime/kv_cache_manager_v2/_core/_kv_cache.py` modified +2/-4 (6 lines); hunks: -1449,8 +1449,7 @@ def _on_stop_committing(self) -> None:; -1485,8 +1484,7 @@ def _unlock_stale_blocks(; symbols: _on_stop_committing, _unlock_stale_blocks，涉及 `_on_stop_committing, _unlock_stale_blocks`。
- 代码 diff 细节:
  - `tests/integration/defs/examples/test_deepseek_v4_pro.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: _deepseekv4_pro_agg_llm_kwargs, _get_llm_vocab_size, _make_token_id_prompt, _run_token_id_smoke_wave
  - `tensorrt_llm/_torch/attention_backend/flashinfer.py` modified +6/-3 (9 lines); hunks: -34,9 +34,12
  - `tensorrt_llm/_torch/cuda_tile_utils.py` modified +7/-1 (8 lines); hunks: -50,7 +50,13 @@ def ceil_div(a, b):; symbols: ceil_div
  - `tensorrt_llm/runtime/kv_cache_manager_v2/_core/_kv_cache.py` modified +2/-4 (6 lines); hunks: -1449,8 +1449,7 @@ def _on_stop_committing(self) -> None:; -1485,8 +1484,7 @@ def _unlock_stale_blocks(; symbols: _on_stop_committing, _unlock_stale_blocks
  - `tensorrt_llm/_torch/attention_backend/triton_prefill.py` modified +3/-1 (4 lines); hunks: -33,7 +33,9; symbols: _get_block_sizes
- 关键代码摘录:

```diff
diff -- tests/integration/defs/examples/test_deepseek_v4_pro.py
@@ -0,0 +1,151 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/attention_backend/flashinfer.py
@@ -34,9 +34,12 @@
-    capability = torch.cuda.get_device_capability()
-    arch_list = f"{capability[0]}.{capability[1]}"
-    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
+    # Guard on a visible GPU: with CUDA_VISIBLE_DEVICES="" (pure client) the
+    # capability query would force a CUDA context at import time.
+    if torch.cuda.is_available():
diff -- tensorrt_llm/_torch/cuda_tile_utils.py
@@ -50,7 +50,13 @@ def ceil_div(a, b):
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/examples/test_deepseek_v4_pro.py` added +151/-0
  - runtime: `tensorrt_llm/_torch/attention_backend/flashinfer.py` modified +6/-3; `tensorrt_llm/_torch/cuda_tile_utils.py` modified +7/-1; `tensorrt_llm/runtime/kv_cache_manager_v2/_core/_kv_cache.py` modified +2/-4; `tensorrt_llm/_torch/attention_backend/triton_prefill.py` modified +3/-1
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/accuracy_core.py`, `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/test_disaggregated_serving.py`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16028 - [None][perf] Port remaining DeepSeek V4 optimizations to main

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16028
- 状态/时间: merged / 2026-07-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu`, `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.h`, `cpp/tensorrt_llm/thop/deepseekV4BlockTableOp.cpp`；关联提交 `4899f00f32e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+1301/-115，可读 patch 1590 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu` added +372/-0 (372 lines); hunks: -0,0 +1,372；`cpp/tensorrt_llm/thop/deepseekV4BlockTableOp.cpp` added +201/-0 (201 lines); hunks: -0,0 +1,201；`cpp/tensorrt_llm/kernels/deepseekV4BlockTable.h` added +43/-0 (43 lines); hunks: -0,0 +1,43。
- 代码 diff 细节:
  - `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu` added +372/-0 (372 lines); hunks: -0,0 +1,372
  - `cpp/tensorrt_llm/thop/deepseekV4BlockTableOp.cpp` added +201/-0 (201 lines); hunks: -0,0 +1,201
  - `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.h` added +43/-0 (43 lines); hunks: -0,0 +1,43
- 关键代码摘录:

```diff
diff -- cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu
@@ -0,0 +1,372 @@
+/*
+ * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
+ * You may obtain a copy of the License at
diff -- cpp/tensorrt_llm/thop/deepseekV4BlockTableOp.cpp
@@ -0,0 +1,201 @@
+/*
+ * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
+ * You may obtain a copy of the License at
diff -- cpp/tensorrt_llm/kernels/deepseekV4BlockTable.h
@@ -0,0 +1,43 @@
```

- 提取文件（未人工审阅）:
  - runtime: `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu` added +372/-0; `cpp/tensorrt_llm/thop/deepseekV4BlockTableOp.cpp` added +201/-0; `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.h` added +43/-0
- 验证与风险: diff 自带测试面 `tests/microbenchmarks/dsv4_block_table_perf.py`, `tests/unittest/_torch/custom_ops/test_deepseek_v4_block_table.py`, `tests/unittest/api_stability/references/trtllm_serve_api.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15919 - [None][feat] Add DeepSeek-V4-Pro curated configs

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15919
- 状态/时间: merged / 2026-07-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/configs/curated/deepseek-v4-pro-latency.yaml`, `examples/configs/curated/deepseek-v4-pro-throughput.yaml`；关联提交 `44f05214ce16`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+90/-0，可读 patch 96 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/configs/curated/deepseek-v4-pro-latency.yaml` added +45/-0 (45 lines); hunks: -0,0 +1,45；`examples/configs/curated/deepseek-v4-pro-throughput.yaml` added +35/-0 (35 lines); hunks: -0,0 +1,35。
- 代码 diff 细节:
  - `examples/configs/curated/deepseek-v4-pro-latency.yaml` added +45/-0 (45 lines); hunks: -0,0 +1,45
  - `examples/configs/curated/deepseek-v4-pro-throughput.yaml` added +35/-0 (35 lines); hunks: -0,0 +1,35
- 关键代码摘录:

```diff
diff -- examples/configs/curated/deepseek-v4-pro-latency.yaml
@@ -0,0 +1,45 @@
+cuda_graph_config:
+  batch_sizes:
+  - 1
+  - 2
+  - 4
+  - 8
diff -- examples/configs/curated/deepseek-v4-pro-throughput.yaml
@@ -0,0 +1,35 @@
+attention_dp_config:
+  enable_balance: true
+cuda_graph_config:
+  batch_sizes:
+  - 1
+  - 2
```

- 提取文件（未人工审阅）:
  - docs: `examples/configs/curated/deepseek-v4-pro-latency.yaml` added +45/-0; `examples/configs/curated/deepseek-v4-pro-throughput.yaml` added +35/-0
- 验证与风险: 该 PR 主要落在文档/示例 `examples/configs/curated/deepseek-v4-pro-latency.yaml`, `examples/configs/curated/deepseek-v4-pro-throughput.yaml`, `examples/configs/curated/lookup.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #16539 - [None][doc] Add DeepSeek-V4 optimization tech blog

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16539
- 状态/时间: merged / 2026-07-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md`；关联提交 `d541ae56800e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+822/-0，可读 patch 838 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md` added +488/-0 (488 lines); hunks: -0,0 +1,488。
- 代码 diff 细节:
  - `docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md` added +488/-0 (488 lines); hunks: -0,0 +1,488
- 关键代码摘录:

```diff
diff -- docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md
@@ -0,0 +1,488 @@
+<!--
+Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
+Licensed under the Apache License, Version 2.0 (the "License");
+you may not use this file except in compliance with the License.
+You may obtain a copy of the License at
+    http://www.apache.org/licenses/LICENSE-2.0
```

- 提取文件（未人工审阅）:
  - docs: `docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md` added +488/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/source/blogs/media/tech_blog26_agentperf_closed_loop_workflow.svg`, `docs/source/blogs/media/tech_blog26_two_level_routing.svg`, `docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #16466 - [None][fix] Fix DeepSeek V4 KV cache warmup handling and serveral other issues

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16466
- 状态/时间: merged / 2026-07-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py`；关联提交 `d94540b429bb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+103/-16，可读 patch 225 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` modified +18/-14 (32 lines); hunks: -53,7 +53,6; -407,32 +406,31 @@ def _expected_valid_blocks(; symbols: _expected_valid_blocks, _split_blockwise_buffer, _read_cache_data，涉及 `_expected_valid_blocks, _split_blockwise_buffer, _read_cache_data`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +29/-0 (29 lines); hunks: -84,6 +84,35 @@ def get_num_attention_layers(self) -> int:; symbols: get_num_attention_layers, test_mtp_extra_tokens_are_in_context_capacity, test_quota_from_max_tokens_models_context_swa_scratch，涉及 `get_num_attention_layers, test_mtp_extra_tokens_are_in_context_capacity, test_quota_from_max_tokens_models_context_swa_scratch`；`tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py` modified +29/-1 (30 lines); hunks: -39,6 +39,27; -407,9 +428,12 @@ def capture(self,; symbols: _save_spec_decode_capture_state, _restore_spec_decode_capture_state, CUDAGraphRunnerConfig, capture，涉及 `_save_spec_decode_capture_state, _restore_spec_decode_capture_state, CUDAGraphRunnerConfig`；`tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/cache_manager.py` modified +3/-1 (4 lines); hunks: -888,7 +888,9 @@ def _add_layer(; symbols: _add_layer，涉及 `_add_layer`。
- 代码 diff 细节:
  - `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` modified +18/-14 (32 lines); hunks: -53,7 +53,6; -407,32 +406,31 @@ def _expected_valid_blocks(; symbols: _expected_valid_blocks, _split_blockwise_buffer, _read_cache_data
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +29/-0 (29 lines); hunks: -84,6 +84,35 @@ def get_num_attention_layers(self) -> int:; symbols: get_num_attention_layers, test_mtp_extra_tokens_are_in_context_capacity, test_quota_from_max_tokens_models_context_swa_scratch
  - `tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py` modified +29/-1 (30 lines); hunks: -39,6 +39,27; -407,9 +428,12 @@ def capture(self,; symbols: _save_spec_decode_capture_state, _restore_spec_decode_capture_state, CUDAGraphRunnerConfig, capture
  - `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/cache_manager.py` modified +3/-1 (4 lines); hunks: -888,7 +888,9 @@ def _add_layer(; symbols: _add_layer
- 关键代码摘录:

```diff
diff -- tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py
@@ -53,7 +53,6 @@
-INDEXER_QUANT_BLOCK_SIZE = 128
@@ -407,32 +406,31 @@ def _expected_valid_blocks(
-    index_head_dim: int = INDEX_HEAD_DIM,
-    quant_block_size: int = INDEXER_QUANT_BLOCK_SIZE,
+    data_size: int,
+    scale_size: int,
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py
@@ -84,6 +84,35 @@ def get_num_attention_layers(self) -> int:
+def test_mtp_extra_tokens_are_in_context_capacity():
+    cache_manager = object.__new__(DeepseekV4CacheManager)
+    cache_manager.pp_layers = [0]
+    cache_manager._compress_ratios = [1]
+    cache_manager._get_attn_bytes_per_block = lambda _attn_type, _layer_idx: 1
+    cache_manager._get_window_size = lambda _compress_ratio, _attn_type: 128
diff -- tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py
@@ -39,6 +39,27 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` modified +18/-14; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +29/-0
  - runtime: `tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py` modified +29/-1; `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/cache_manager.py` modified +3/-1
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/_torch/executor/test_pytorch_model_engine.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16540 - [None][test] Add DeepSeek-V4-Pro perf sanity cases on GB300

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16540
- 状态/时间: merged / 2026-07-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_ctx_ep4_384.yaml`, `tests/scripts/perf-sanity/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep16_slots384.yaml`, `tests/scripts/perf-sanity/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep16_slots416.yaml`, `tests/scripts/perf-sanity/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep32_slots384.yaml`, `tests/scripts/perf-sanity/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep32_slots416.yaml` 等 13 个文件；关联提交 `8bd00e4e3e56`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+1316/-29，可读 patch 909 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con4301_ctx12_dep4_gen1_dep8_eplb384_mtp1_ccb-NIXL.yaml` added +172/-0 (172 lines); hunks: -0,0 +1,172；`tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml` added +107/-0 (107 lines); hunks: -0,0 +1,107；`tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` added +105/-0 (105 lines); hunks: -0,0 +1,105；`tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx6_dep4_gen1_dep16_eplb384_mtp3_ccb-NIXL.yaml` added +105/-0 (105 lines); hunks: -0,0 +1,105。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con4301_ctx12_dep4_gen1_dep8_eplb384_mtp1_ccb-NIXL.yaml` added +172/-0 (172 lines); hunks: -0,0 +1,172
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml` added +107/-0 (107 lines); hunks: -0,0 +1,107
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` added +105/-0 (105 lines); hunks: -0,0 +1,105
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx6_dep4_gen1_dep16_eplb384_mtp3_ccb-NIXL.yaml` added +105/-0 (105 lines); hunks: -0,0 +1,105
  - `tests/scripts/perf-sanity/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_ctx_ep4_384.yaml` added +65/-0 (65 lines)
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con4301_ctx12_dep4_gen1_dep8_eplb384_mtp1_ccb-NIXL.yaml
@@ -0,0 +1,172 @@
+metadata:
+  model_name: deepseek_v4_pro_fp4
+  precision: fp4
+  model_dir_name: DeepSeek-V4-Pro
+  supported_gpus:
+  - GB300
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml
@@ -0,0 +1,107 @@
+metadata:
+  model_name: deepseek_v4_pro_fp4
+  precision: fp4
+  model_dir_name: DeepSeek-V4-Pro
+  supported_gpus:
+  - GB300
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml
@@ -0,0 +1,105 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con4301_ctx12_dep4_gen1_dep8_eplb384_mtp1_ccb-NIXL.yaml` added +172/-0; `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml` added +107/-0; `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` added +105/-0; `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx6_dep4_gen1_dep16_eplb384_mtp3_ccb-NIXL.yaml` added +105/-0; `tests/scripts/perf-sanity/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_ctx_ep4_384.yaml` added +65/-0; `tests/scripts/perf-sanity/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep16_slots384.yaml` added +65/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/perf/_model_paths.py`, `tests/integration/defs/perf/test_perf_sanity.py`, `tests/integration/test_lists/test-db/l0_gb300_multi_gpus_perf_sanity.yml`, `tests/integration/test_lists/test-db/l0_gb300_multi_nodes_perf_sanity_ctx12_node1_gpu4_gen1_node2_gpu8.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16611 - [None][test] Add deepseek v4 pro cases on the qa side

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16611
- 状态/时间: merged / 2026-07-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_ctx_ep4_384.yaml`, `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep16_slots384.yaml`, `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep16_slots416.yaml`, `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep32_slots384.yaml`, `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep32_slots416.yaml` 等 12 个文件；关联提交 `4fb31cb937ab`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+910/-0，可读 patch 342 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con1229_ctx7_dep4_gen1_dep8_eplb384_mtp3_ccb-NIXL.yaml` added +106/-0 (106 lines); hunks: -0,0 +1,106；`tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx8_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` added +106/-0 (106 lines); hunks: -0,0 +1,106；`tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con2_ctx1_dep4_gen5_tep4_eplb0_mtp3_ccb-NIXL.yaml` added +104/-0 (104 lines); hunks: -0,0 +1,104；`tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_ctx_ep4_384.yaml` added +65/-0 (65 lines)。
- 代码 diff 细节:
  - `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con1229_ctx7_dep4_gen1_dep8_eplb384_mtp3_ccb-NIXL.yaml` added +106/-0 (106 lines); hunks: -0,0 +1,106
  - `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx8_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` added +106/-0 (106 lines); hunks: -0,0 +1,106
  - `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con2_ctx1_dep4_gen5_tep4_eplb0_mtp3_ccb-NIXL.yaml` added +104/-0 (104 lines); hunks: -0,0 +1,104
  - `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_ctx_ep4_384.yaml` added +65/-0 (65 lines)
  - `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep16_slots384.yaml` added +65/-0 (65 lines)
- 关键代码摘录:

```diff
diff -- tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con1229_ctx7_dep4_gen1_dep8_eplb384_mtp3_ccb-NIXL.yaml
@@ -0,0 +1,106 @@
+metadata:
+  model_name: deepseek_v4_pro_fp4
+  precision: fp4
+  model_dir_name: DeepSeek-V4-Pro
+  supported_gpus:
+  - GB300
diff -- tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx8_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml
@@ -0,0 +1,106 @@
+metadata:
+  model_name: deepseek_v4_pro_fp4
+  precision: fp4
+  model_dir_name: DeepSeek-V4-Pro
+  supported_gpus:
+  - GB300
diff -- tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con2_ctx1_dep4_gen5_tep4_eplb0_mtp3_ccb-NIXL.yaml
@@ -0,0 +1,104 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con1229_ctx7_dep4_gen1_dep8_eplb384_mtp3_ccb-NIXL.yaml` added +106/-0; `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx8_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` added +106/-0; `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con2_ctx1_dep4_gen5_tep4_eplb0_mtp3_ccb-NIXL.yaml` added +104/-0; `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_ctx_ep4_384.yaml` added +65/-0; `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep16_slots384.yaml` added +65/-0; `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep16_slots416.yaml` added +65/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/qa/llm_perf_disagg.yml`, `tests/integration/test_lists/qa/llm_perf_multinode.txt`, `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_ctx_ep4_384.yaml`, `tests/scripts/perf/disaggregated/deepseek-v4-pro-eplb/moe_load_balancer_gen_ep16_slots384.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16433 - [None][fix] Load DeepSeek V4 mixed-precision NVFP4 checkpoints

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16433
- 状态/时间: merged / 2026-07-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；关联提交 `f52f3feadd6e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+87/-0，可读 patch 123 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +41/-0 (41 lines); hunks: -1,3 +1,6; -296,6 +299,43 @@ def _resolve_enable_fused_hc(config: PretrainedConfig) -> b...; symbols: _resolve_enable_fused_hc, _normalize_deepseek_v4_nvfp4_mixed_precision_config, _copy_deepseek_v4_fused_a_weight_scale, get_model_defaults，涉及 `_resolve_enable_fused_hc, _normalize_deepseek_v4_nvfp4_mixed_precision_config, _copy_deepseek_v4_fused_a_weight_scale`；`tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +46/-0 (46 lines); hunks: -1,3 +1,6; -33,6 +36,7; symbols: test_deepseek_v4_moe_auto_backend_on_blackwell, test_deepseek_v4_nvfp4_mixed_precision_config, test_deepseek_v4_routed_moe_quant_config_from_mxfp4_header，涉及 `test_deepseek_v4_moe_auto_backend_on_blackwell, test_deepseek_v4_nvfp4_mixed_precision_config, test_deepseek_v4_routed_moe_quant_config_from_mxfp4_header`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +41/-0 (41 lines); hunks: -1,3 +1,6; -296,6 +299,43 @@ def _resolve_enable_fused_hc(config: PretrainedConfig) -> b...; symbols: _resolve_enable_fused_hc, _normalize_deepseek_v4_nvfp4_mixed_precision_config, _copy_deepseek_v4_fused_a_weight_scale, get_model_defaults
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +46/-0 (46 lines); hunks: -1,3 +1,6; -33,6 +36,7; symbols: test_deepseek_v4_moe_auto_backend_on_blackwell, test_deepseek_v4_nvfp4_mixed_precision_config, test_deepseek_v4_routed_moe_quant_config_from_mxfp4_header
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -1,3 +1,6 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
@@ -296,6 +299,43 @@ def _resolve_enable_fused_hc(config: PretrainedConfig) -> bool:
+def _normalize_deepseek_v4_nvfp4_mixed_precision_config(
+    model_config: ModelConfig[PretrainedConfig],
+) -> ModelConfig[PretrainedConfig]:
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv4.py
@@ -1,3 +1,6 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
@@ -33,6 +36,7 @@
+    _normalize_deepseek_v4_nvfp4_mixed_precision_config,
@@ -442,6 +446,48 @@ def test_deepseek_v4_moe_auto_backend_on_blackwell(monkeypatch):
+def test_deepseek_v4_nvfp4_mixed_precision_config():
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +41/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +46/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16734 - [None][perf] Avoid implicit device-scalar syncs in DeepSeek-V4 ctx sparse metadata

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16734
- 状态/时间: merged / 2026-07-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`；关联提交 `29919947fcc5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+82/-4，可读 patch 166 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +44/-0 (44 lines); hunks: -449,6 +449,50 @@ def test_mixed_context_generation_position_ids_follow_compa...; symbols: test_mixed_context_generation_position_ids_follow_compact_output, test_ctx_position_ids_host_sizes_match_device_scalar_fallback, _run, precompute_freqs_cis，涉及 `test_mixed_context_generation_position_ids_follow_compact_output, test_ctx_position_ids_host_sizes_match_device_scalar_fallback, _run`；`tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py` modified +38/-4 (42 lines); hunks: -274,6 +274,7 @@ def __post_init__(self):; -736,12 +737,18 @@ def prepare(self):; symbols: __post_init__, prepare, prepare_compressed_kv_metadata，涉及 `__post_init__, prepare, prepare_compressed_kv_metadata`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +44/-0 (44 lines); hunks: -449,6 +449,50 @@ def test_mixed_context_generation_position_ids_follow_compa...; symbols: test_mixed_context_generation_position_ids_follow_compact_output, test_ctx_position_ids_host_sizes_match_device_scalar_fallback, _run, precompute_freqs_cis
  - `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py` modified +38/-4 (42 lines); hunks: -274,6 +274,7 @@ def __post_init__(self):; -736,12 +737,18 @@ def prepare(self):; symbols: __post_init__, prepare, prepare_compressed_kv_metadata
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py
@@ -449,6 +449,50 @@ def test_mixed_context_generation_position_ids_follow_compact_output():
+@pytest.mark.parametrize(
+    "compress_ratio,cached_tokens,kv_lens",
+    [
+        pytest.param(1, [0], [4096], id="cr1_single"),
+        pytest.param(4, [0, 75, 4000], [4096, 4171, 8096], id="cr4_multi_boundary"),
+        pytest.param(128, [0], [64], id="cr128_empty_output"),
diff -- tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py
@@ -274,6 +274,7 @@ def __post_init__(self):
+        self._ctx_output_sizes: Optional[Dict[int, int]] = None
@@ -736,12 +737,18 @@ def prepare(self):
+        # Host-side per-ratio ctx compressed-token counts (Python ints), so
+        # _compute_ctx_compressed_position_ids never reads a device scalar
+        # (implicit D2H + stream sync) for its arange size / slice bound.
+        ctx_output_sizes: Optional[Dict[int, int]] = None
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +44/-0
  - runtime: `tensorrt_llm/_torch/attention_backend/sparse/deepseek_v4/deepseek_v4.py` modified +38/-4
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16881 - [https://nvbugs/6479863][fix] Use scalar SwiGLU limit for DeepSeek V4 FP8 MoE

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16881
- 状态/时间: merged / 2026-07-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`；关联提交 `7a64f2660415`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+11/-1，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +11/-1 (12 lines); hunks: -1517,7 +1517,17 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +11/-1 (12 lines); hunks: -1517,7 +1517,17 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -1517,7 +1517,17 @@ def __init__(
-            if supports_swiglu_limit and not kernel_requires_bias_for_swiglu_limit:
+            # DeepSeek-V4 supplies a uniform scalar limit. The TRTLLM-Gen FP8
+            # path consumes it directly and rejects the redundant tensor.
+            requires_scalar_only_swiglu_limit = (
+                moe_cls is TRTLLMGenFusedMoE
+                and experts_quant_config.quant_mode.has_fp8_block_scales()
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +11/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17273 - [TRTLLM-14597][perf] Fuse the DSv4 MLA prologue: kv_a_layernorm, q_nope FP8 quant and Q RoPE

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17273
- 状态/时间: merged / 2026-08-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu`, `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h`, `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；关联提交 `0eeda343df8c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+2461/-222，可读 patch 3464 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +468/-58 (526 lines); hunks: -1,28 +1,40; -39,6 +51,7; symbols: _source_calls, _write_safetensors_header, test_deepseek_v4_q_b_layernorm_differs_from_joint_flat_rms, test_deepseek_v4_mla_q_b_layernorm_init_and_forward_shape，涉及 `_source_calls, _write_safetensors_header, test_deepseek_v4_q_b_layernorm_differs_from_joint_flat_rms`；`cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` modified +295/-38 (333 lines); hunks: -17,11 +17,13; -31,6 +33,23 @@ namespace；`cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` modified +42/-3 (45 lines); hunks: -63,7 +63,9 @@ torch::Tensor deepseekV4QNorm(torch::Tensor q, int64_t numHead...; -112,11 +114,46 @@ void deepseekV4QNormFusedFp8(torch::Tensor q, torch::Tenso...；`cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h` modified +9/-1 (10 lines); hunks: -18,6 +18,7; -41,9 +42,16 @@ void invokeDeepseekV4QNorm(。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +468/-58 (526 lines); hunks: -1,28 +1,40; -39,6 +51,7; symbols: _source_calls, _write_safetensors_header, test_deepseek_v4_q_b_layernorm_differs_from_joint_flat_rms, test_deepseek_v4_mla_q_b_layernorm_init_and_forward_shape
  - `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` modified +295/-38 (333 lines); hunks: -17,11 +17,13; -31,6 +33,23 @@ namespace
  - `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` modified +42/-3 (45 lines); hunks: -63,7 +63,9 @@ torch::Tensor deepseekV4QNorm(torch::Tensor q, int64_t numHead...; -112,11 +114,46 @@ void deepseekV4QNormFusedFp8(torch::Tensor q, torch::Tenso...
  - `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h` modified +9/-1 (10 lines); hunks: -18,6 +18,7; -41,9 +42,16 @@ void invokeDeepseekV4QNorm(
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv4.py
@@ -1,28 +1,40 @@
-import ast
-import textwrap
+from types import SimpleNamespace
+from unittest.mock import patch
+from torch import nn
+from utils.util import skip_pre_blackwell
diff -- cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu
@@ -17,11 +17,13 @@
+#include "tensorrt_llm/common/envUtils.h"
+#include <type_traits>
@@ -31,6 +33,23 @@ namespace
+// FP8 is one byte per element, so an N-element vector is an N-byte store.
+template <int BYTES>
+struct Fp8VecStore;
diff -- cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp
@@ -63,7 +63,9 @@ torch::Tensor deepseekV4QNorm(torch::Tensor q, int64_t numHeads, int64_t headDim
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +468/-58
  - runtime: `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu` modified +295/-38; `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp` modified +42/-3; `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h` modified +9/-1
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/test_attention_mla.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16224 - [None][feat] Enable DeepSeek-V4 and DSA (DeepSeek-V3.2/GLM) serving on SM120 via FlashInfer sparse-MLA

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16224
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；关联提交 `2f22de218d5b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+1667/-62，可读 patch 2503 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +6/-5 (11 lines); hunks: -2544,12 +2544,13 @@ def forward(; symbols: forward, DeepseekV4ForCausalLM, get_model_defaults, get_preferred_kv_cache_manager_version，涉及 `forward, DeepseekV4ForCausalLM, get_model_defaults`；`tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +75/-18 (93 lines); hunks: -13,10 +13,11; -167,6 +168,20 @@ def test_deepseek_v4_kv_cache_defaults_and_v2_preference():; symbols: test_deepseek_v4_kv_cache_defaults_and_v2_preference, test_deepseek_v4_fp8_ds_mla_uses_256_token_blocks, LlmArgs, test_deepseek_v4_weight_remap_for_mxfp4_routed_experts，涉及 `test_deepseek_v4_kv_cache_defaults_and_v2_preference, test_deepseek_v4_fp8_ds_mla_uses_256_token_blocks, LlmArgs`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +2/-0 (2 lines); hunks: -97,6 +97,7 @@ def test_quota_from_max_tokens_models_context_swa_scratch():; -131,6 +132,7 @@ def test_needed_resource_uses_context_swa_scratch_slope():; symbols: test_quota_from_max_tokens_models_context_swa_scratch, test_needed_resource_uses_context_swa_scratch_slope，涉及 `test_quota_from_max_tokens_models_context_swa_scratch, test_needed_resource_uses_context_swa_scratch_slope`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +6/-5 (11 lines); hunks: -2544,12 +2544,13 @@ def forward(; symbols: forward, DeepseekV4ForCausalLM, get_model_defaults, get_preferred_kv_cache_manager_version
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +75/-18 (93 lines); hunks: -13,10 +13,11; -167,6 +168,20 @@ def test_deepseek_v4_kv_cache_defaults_and_v2_preference():; symbols: test_deepseek_v4_kv_cache_defaults_and_v2_preference, test_deepseek_v4_fp8_ds_mla_uses_256_token_blocks, LlmArgs, test_deepseek_v4_weight_remap_for_mxfp4_routed_experts
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +2/-0 (2 lines); hunks: -97,6 +97,7 @@ def test_quota_from_max_tokens_models_context_swa_scratch():; -131,6 +132,7 @@ def test_needed_resource_uses_context_swa_scratch_slope():; symbols: test_quota_from_max_tokens_models_context_swa_scratch, test_needed_resource_uses_context_swa_scratch_slope
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -2544,12 +2544,13 @@ def forward(
-        return {
-            "kv_cache_config": {
-                "tokens_per_block": 128,
-                "enable_swa_scratch_reuse": True,
-            }
+        kv_cache_defaults = {
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv4.py
@@ -13,10 +13,11 @@
-from utils.util import skip_pre_blackwell
+from utils.util import getSMVersion, skip_blackwell_geforce, skip_pre_blackwell
+from tensorrt_llm._torch.attention_backend.fmha import FallbackFmha, FlashInferSparseMlaFmha
@@ -167,6 +168,20 @@ def test_deepseek_v4_kv_cache_defaults_and_v2_preference():
+def test_deepseek_v4_fp8_ds_mla_uses_256_token_blocks() -> None:
+    class LlmArgs:
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py
@@ -97,6 +97,7 @@ def test_quota_from_max_tokens_models_context_swa_scratch():
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +6/-5
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +75/-18; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +2/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_rtx_pro_6000.yml`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/_torch/attention/sparse/dsa/test_dsa_indexer.py`, `tests/unittest/_torch/attention/sparse/test_flashinfer_utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18185 - [https://nvbugs/6644226][fix] Reduce DeepSeek V4 EPLB loading memory

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18185
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；关联提交 `36138a2c8e03`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+87/-10，可读 patch 210 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +42/-1 (43 lines); hunks: -45,6 +45,7; -61,6 +62,7; symbols: _load_weights_impl, split_kv_b_proj, pageout_previous_moe_layer, load_flat_hc_weights，涉及 `_load_weights_impl, split_kv_b_proj, pageout_previous_moe_layer`；`tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +45/-0 (45 lines); hunks: -45,6 +45,7; -206,6 +207,50 @@ def test_deepseek_v4_weight_remap_for_fp8_routed_experts():; symbols: test_deepseek_v4_weight_remap_for_fp8_routed_experts, test_deepseek_v4_eplb_weight_loader_pages_out_each_moe_layer, test_deepseek_v4_fused_a_weight_scale_rebuilds_fp8_shape，涉及 `test_deepseek_v4_weight_remap_for_fp8_routed_experts, test_deepseek_v4_eplb_weight_loader_pages_out_each_moe_layer, test_deepseek_v4_fused_a_weight_scale_rebuilds_fp8_shape`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +42/-1 (43 lines); hunks: -45,6 +45,7; -61,6 +62,7; symbols: _load_weights_impl, split_kv_b_proj, pageout_previous_moe_layer, load_flat_hc_weights
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +45/-0 (45 lines); hunks: -45,6 +45,7; -206,6 +207,50 @@ def test_deepseek_v4_weight_remap_for_fp8_routed_experts():; symbols: test_deepseek_v4_weight_remap_for_fp8_routed_experts, test_deepseek_v4_eplb_weight_loader_pages_out_each_moe_layer, test_deepseek_v4_fused_a_weight_scale_rebuilds_fp8_shape
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -45,6 +45,7 @@
+from tensorrt_llm._torch.models.checkpoints.base_weight_loader import ConsumableWeightsDict
@@ -61,6 +62,7 @@
+from ..mmap_utils import pageout_file_backed_regions
@@ -574,11 +576,12 @@ def _load_weights_impl(self, weights: Dict, skip_modules: List[str] = []):
-            weights = _remap_deepseek_v4_checkpoint_keys(
+            remapped_weights = _remap_deepseek_v4_checkpoint_keys(
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv4.py
@@ -45,6 +45,7 @@
+    DeepseekV4WeightLoader,
@@ -206,6 +207,50 @@ def test_deepseek_v4_weight_remap_for_fp8_routed_experts():
+def test_deepseek_v4_eplb_weight_loader_pages_out_each_moe_layer(monkeypatch):
+    model = torch.nn.Module()
+    model.model = torch.nn.Module()
+    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +42/-1
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +45/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/waives.txt`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16940 - [TRTLLM-14116][feat] Add DeepSeek-V4 Hopper support

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16940
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/models/core/deepseek_v4/README.md`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`, `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py`；关联提交 `e68f58149ba0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+1306/-248，可读 patch 1960 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/models/core/deepseek_v4/README.md` modified +15/-15 (30 lines); hunks: -41,8 +41,7 @@ for how to build TensorRT LLM from source and start a TRT-LLM...; -56,15 +55,16 @@ below follows the model list published on the；`tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +8/-1 (9 lines); hunks: -459,6 +459,11 @@ def _emit_or_collect(model_key: str, tensor: torch.Tensor):; -2548,7 +2553,9 @@ def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> d...; symbols: _emit_or_collect, get_model_defaults，涉及 `_emit_or_collect, get_model_defaults`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +25/-18 (43 lines); hunks: -18,6 +18,7; -924,24 +925,30 @@ def _create_deepseek_v4_cache_manager(self, compress_ratio...; symbols: _create_deepseek_v4_cache_manager，涉及 `_create_deepseek_v4_cache_manager`；`tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +27/-3 (30 lines); hunks: -156,7 +156,10 @@ def test_deepseek_v4_fused_hc_default_enabled(monkeypatch):; -168,7 +171,25 @@ def test_deepseek_v4_kv_cache_defaults_and_v2_preference():; symbols: test_deepseek_v4_fused_hc_default_enabled, test_deepseek_v4_kv_cache_defaults_and_v2_preference, test_deepseek_v4_fp8_ds_mla_uses_256_token_blocks，涉及 `test_deepseek_v4_fused_hc_default_enabled, test_deepseek_v4_kv_cache_defaults_and_v2_preference, test_deepseek_v4_fp8_ds_mla_uses_256_token_blocks`。
- 代码 diff 细节:
  - `examples/models/core/deepseek_v4/README.md` modified +15/-15 (30 lines); hunks: -41,8 +41,7 @@ for how to build TensorRT LLM from source and start a TRT-LLM...; -56,15 +55,16 @@ below follows the model list published on the
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +8/-1 (9 lines); hunks: -459,6 +459,11 @@ def _emit_or_collect(model_key: str, tensor: torch.Tensor):; -2548,7 +2553,9 @@ def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> d...; symbols: _emit_or_collect, get_model_defaults
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +25/-18 (43 lines); hunks: -18,6 +18,7; -924,24 +925,30 @@ def _create_deepseek_v4_cache_manager(self, compress_ratio...; symbols: _create_deepseek_v4_cache_manager
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +27/-3 (30 lines); hunks: -156,7 +156,10 @@ def test_deepseek_v4_fused_hc_default_enabled(monkeypatch):; -168,7 +171,25 @@ def test_deepseek_v4_kv_cache_defaults_and_v2_preference():; symbols: test_deepseek_v4_fused_hc_default_enabled, test_deepseek_v4_kv_cache_defaults_and_v2_preference, test_deepseek_v4_fp8_ds_mla_uses_256_token_blocks
  - `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` modified +3/-2 (5 lines); hunks: -43,15 +43,15; -78,6 +78,7 @@ def _create_deepseek_v4_manager(; symbols: _create_deepseek_v4_manager
- 关键代码摘录:

```diff
diff -- examples/models/core/deepseek_v4/README.md
@@ -41,8 +41,7 @@ for how to build TensorRT LLM from source and start a TRT-LLM Docker container.
-DeepSeek-V4 is only supported on Blackwell GPUs (`SM100+`) in the current PyTorch backend
-implementation. Pre-Blackwell GPUs are not supported for this model path.
+DeepSeek-V4 is supported on Hopper (`SM90`) and Blackwell (`SM100+`) GPUs in the PyTorch backend.
@@ -56,15 +55,16 @@ below follows the model list published on the
-maximum sequence length, and runtime batch size. For initial bring-up, an 8xB200 node is enough for
-Flash checkpoints and the FP4 + FP8 mixed DeepSeek-V4-Pro checkpoint. DeepSeek-V4-Pro-Base is larger
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -459,6 +459,11 @@ def _emit_or_collect(model_key: str, tensor: torch.Tensor):
+        # Hopper's W4A16 MXFP4 loader consumes the legacy suffix, while the
+        # Blackwell loaders consume the canonical suffix. Both keys reference
+        # the same packed E8M0 scale tensor.
+        if ".mlp.experts." in model_key and model_key.endswith(".weight_scale"):
+            out[f"{model_key}_inv"] = tensor
@@ -2548,7 +2553,9 @@ def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> dict:
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py
@@ -18,6 +18,7 @@
```

- 提取文件（未人工审阅）:
  - docs: `examples/models/core/deepseek_v4/README.md` modified +15/-15
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +8/-1
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +25/-18; `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +27/-3; `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` modified +3/-2
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`, `tests/unittest/_torch/attention/sparse/test_sparse_mla_forward.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`, `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17137 - [https://nvbugs/6480621][test] Revert to 60-second KV transfer timeout for GB300 DeepSeek V4 Pro disaggregated perf-sanity

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17137
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml`；关联提交 `3c4dc51f9335`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-2，可读 patch 28 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` modified +5/-2 (7 lines); hunks: -41,6 +41,9 @@ environment:; -67,7 +70,7 @@ worker_config:。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` modified +5/-2 (7 lines); hunks: -41,6 +41,9 @@ environment:; -67,7 +70,7 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml
@@ -41,6 +41,9 @@ environment:
+# Keep this stage as explicit coverage while the precheck is globally opt-in.
+cache_transceiver_precheck:
+  enabled: true
@@ -67,7 +70,7 @@ worker_config:
-      kv_transfer_timeout_ms: 600000
+      kv_transfer_timeout_ms: 60000
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml` modified +5/-2
- 验证与风险: diff 自带测试面 `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18306 - [https://nvbugs/6670227][fix] Drop redundant min_tokens from DSv4-Pro token-boundary smoke

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18306
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/examples/test_deepseek_v4_pro.py`；关联提交 `40b9cbc2f4c7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+0/-2，可读 patch 16 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/examples/test_deepseek_v4_pro.py` modified +0/-1 (1 lines); hunks: -121,7 +121,6 @@ def _run_token_id_smoke_wave(llm, prompt_lengths, max_tokens...; symbols: _run_token_id_smoke_wave，涉及 `_run_token_id_smoke_wave`。
- 代码 diff 细节:
  - `tests/integration/defs/examples/test_deepseek_v4_pro.py` modified +0/-1 (1 lines); hunks: -121,7 +121,6 @@ def _run_token_id_smoke_wave(llm, prompt_lengths, max_tokens...; symbols: _run_token_id_smoke_wave
- 关键代码摘录:

```diff
diff -- tests/integration/defs/examples/test_deepseek_v4_pro.py
@@ -121,7 +121,6 @@ def _run_token_id_smoke_wave(llm, prompt_lengths, max_tokens, vocab_size):
-        min_tokens=max_tokens,
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/examples/test_deepseek_v4_pro.py` modified +0/-1
- 验证与风险: diff 自带测试面 `tests/integration/defs/examples/test_deepseek_v4_pro.py`, `tests/integration/test_lists/waives.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18183 - [None][chore] Update trtllm-gen FMHA kernels and cubins

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18183
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/trtllmGen_fmha_export/Dsv4Constants.h`；关联提交 `6c1ce33e7fbb`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3000 个文件，+5320/-4078，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)；`cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ32Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)；`cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ8Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)；`cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)。
- 代码 diff 细节:
  - `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)
  - `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ32Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)
  - `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ8Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)
  - `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)
  - `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvVarSeqQ32Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ32Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ8Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvVarSeqQ32Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvVarSeqQ8Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst`, `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ32Kv128StaticSwapsAbForGen.cubin.tar.zst`, `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ8Kv128StaticSwapsAbForGen.cubin.tar.zst`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18298 - [None][test] Add AgentX DeepSeek-V4-Pro-DSpark perf-sanity lanes on GB300

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18298
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`；关联提交 `be3fecb42433`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+1568/-16，可读 patch 1813 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` added +133/-0 (133 lines); hunks: -0,0 +1,133；`tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +133/-0 (133 lines); hunks: -0,0 +1,133；`tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` added +133/-0 (133 lines); hunks: -0,0 +1,133；`tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +133/-0 (133 lines); hunks: -0,0 +1,133。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` added +133/-0 (133 lines); hunks: -0,0 +1,133
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +133/-0 (133 lines); hunks: -0,0 +1,133
  - `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` added +133/-0 (133 lines); hunks: -0,0 +1,133
  - `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +133/-0 (133 lines); hunks: -0,0 +1,133
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml
@@ -0,0 +1,133 @@
+metadata:
+  model_name: deepseek_v4_pro_dspark
+  precision: fp4
+  model_dir_name: DeepSeek-V4-Pro-DSpark
+  supported_gpus:
+  - GB300
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml
@@ -0,0 +1,133 @@
+metadata:
+  model_name: deepseek_v4_pro_dspark
+  precision: fp4
+  model_dir_name: DeepSeek-V4-Pro-DSpark
+  supported_gpus:
+  - GB300
diff -- tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml
@@ -0,0 +1,133 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` added +133/-0; `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +133/-0; `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` added +133/-0; `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +133/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/.test_durations`, `tests/integration/defs/perf/README_test_perf_sanity.md`, `tests/integration/defs/perf/agentx_client.py`, `tests/integration/defs/perf/test_perf_sanity.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18633 - [None][test] Add the 40-GPU AgentX DeepSeek-V4-Pro-DSpark case to post-merge and switch both cases to the NVFP4 checkpoint

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18633
- 状态/时间: merged / 2026-09-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`；关联提交 `9964d34d67ad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+48/-12，可读 patch 141 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,7 +1,7; -84,7 +84,7 @@ worker_config:；`tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,7 +1,7; -84,7 +84,7 @@ worker_config:；`tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,7 +1,7; -84,7 +84,7 @@ worker_config:；`tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,7 +1,7; -84,7 +84,7 @@ worker_config:。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,7 +1,7; -84,7 +84,7 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,7 +1,7; -84,7 +84,7 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,7 +1,7; -84,7 +84,7 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,7 +1,7; -84,7 +84,7 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml
@@ -1,7 +1,7 @@
-  model_name: deepseek_v4_pro_dspark
+  model_name: deepseek_v4_pro_nvfp4_dspark
-  model_dir_name: DeepSeek-V4-Pro-DSpark
+  model_dir_name: DeepSeek-V4-Pro-nvfp4-DSpark
@@ -84,7 +84,7 @@ worker_config:
-      speculative_model: DeepSeek-V4-Pro-DSpark
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml
@@ -1,7 +1,7 @@
-  model_name: deepseek_v4_pro_dspark
+  model_name: deepseek_v4_pro_nvfp4_dspark
-  model_dir_name: DeepSeek-V4-Pro-DSpark
+  model_dir_name: DeepSeek-V4-Pro-nvfp4-DSpark
@@ -84,7 +84,7 @@ worker_config:
-      speculative_model: DeepSeek-V4-Pro-DSpark
diff -- tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml
@@ -1,7 +1,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` modified +3/-3; `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` modified +3/-3; `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1156_ctx2_dep8_gen1_dep8_eplb0_dspark3_ccb-NIXL.yaml` modified +3/-3; `tests/scripts/perf/disaggregated/gb300_deepseek-v4-pro-dspark_agentx_con1456_ctx3_dep8_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` modified +3/-3
- 验证与风险: diff 自带测试面 `tests/integration/defs/.test_durations`, `tests/integration/defs/perf/_model_paths.py`, `tests/integration/test_lists/qa/llm_perf_multinode.txt`, `tests/integration/test_lists/test-db/l0_gb300_multi_nodes_perf_sanity_ctx3_node2_gpu8_gen1_node4_gpu16.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18723 - [None][feat] Enable NVFP4 KV for DSV4

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18723
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py` 等 9 个文件；关联提交 `c8a88ab98985`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+1790/-159，可读 patch 2887 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +253/-40 (293 lines); hunks: -15,6 +15,7; -52,7 +53,7; symbols: get_attn_dim, get_token_bytes, _estimate_non_sliding_attn_size_per_token，涉及 `get_attn_dim, get_token_bytes, _estimate_non_sliding_attn_size_per_token`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +129/-6 (135 lines); hunks: -19,6 +19,7; -27,10 +28,13; symbols: DeepseekV4TrtllmAttention, uses_fp4_mla_attention, _configure_compress_quant_mode, update_quant_config，涉及 `DeepseekV4TrtllmAttention, uses_fp4_mla_attention, _configure_compress_quant_mode`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py` modified +23/-0 (23 lines); hunks: -44,6 +44,7 @@ class KVCacheDtype(IntEnum):; -52,8 +53,11 @@ class KVCacheDtype(IntEnum):; symbols: KVCacheDtype, resolve_kv_cache_dtype, Compressor, __init__，涉及 `KVCacheDtype, resolve_kv_cache_dtype, Compressor`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_kernel.py` modified +15/-0 (15 lines); hunks: -1963,13 +1963,16 @@ def test_fused_postprocess_scatter(; -2070,13 +2073,16 @@ def test_fused_postprocess_scatter_masked_batches(; symbols: test_fused_postprocess_scatter, test_fused_postprocess_scatter_masked_batches, test_fused_postprocess_scatter_fp8_pertensor, test_fused_postprocess_scatter_fp8_blockwise，涉及 `test_fused_postprocess_scatter, test_fused_postprocess_scatter_masked_batches, test_fused_postprocess_scatter_fp8_pertensor`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +253/-40 (293 lines); hunks: -15,6 +15,7; -52,7 +53,7; symbols: get_attn_dim, get_token_bytes, _estimate_non_sliding_attn_size_per_token
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +129/-6 (135 lines); hunks: -19,6 +19,7; -27,10 +28,13; symbols: DeepseekV4TrtllmAttention, uses_fp4_mla_attention, _configure_compress_quant_mode, update_quant_config
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py` modified +23/-0 (23 lines); hunks: -44,6 +44,7 @@ class KVCacheDtype(IntEnum):; -52,8 +53,11 @@ class KVCacheDtype(IntEnum):; symbols: KVCacheDtype, resolve_kv_cache_dtype, Compressor, __init__
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_kernel.py` modified +15/-0 (15 lines); hunks: -1963,13 +1963,16 @@ def test_fused_postprocess_scatter(; -2070,13 +2073,16 @@ def test_fused_postprocess_scatter_masked_batches(; symbols: test_fused_postprocess_scatter, test_fused_postprocess_scatter_masked_batches, test_fused_postprocess_scatter_fp8_pertensor, test_fused_postprocess_scatter_fp8_blockwise
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +12/-0 (12 lines); hunks: -1787,10 +1787,16 @@ def __init__(self, head_dim: int, tokens_per_block: int...; -1902,13 +1908,16 @@ def fake_postprocess_scatter(; symbols: __init__, get_buffers, get_compress_scale_buffers, _create_small_compressor
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py
@@ -15,6 +15,7 @@
+from math import gcd
@@ -52,7 +53,7 @@
-from .compressor import KVCacheDtype
+from .compressor import NVFP4_COMPRESS_RESIDUAL_DIM, KVCacheDtype
@@ -62,6 +63,10 @@
+COMPRESS_BLOCK_SCALE_ROLE = DataRole("deepseek_v4_compress_block_scale")
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py
@@ -19,6 +19,7 @@
+from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
@@ -27,10 +28,13 @@
+from tensorrt_llm.bindings import DataType
+from tensorrt_llm.quantization import QuantMode
+from ..dsa.backend import _get_nvfp4_mla_kv_cache_amax
-from .compressor import Compressor
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py
@@ -44,6 +44,7 @@ class KVCacheDtype(IntEnum):
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +253/-40; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +129/-6; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py` modified +23/-0; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py` modified +5/-3; `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu` modified +2/-1
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_kernel.py` modified +15/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +12/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +2/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/test_glm52.py`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/test-db/l0_dgx_b300.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18783 - [None][feat] Add DeepSeek-V4 support to NVFP4 cold-page KV Cache Compression

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18783
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`；关联提交 `d45727804501`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+1415/-115，可读 patch 2139 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +203/-1 (204 lines); hunks: -15,6 +15,7; -33,19 +34,29; symbols: _create_deepseek_v4_cache_manager, test_nvfp4_cold_page_codec_accepts_real_csa_hca_lifecycle, test_nvfp4_cold_page_codec_migrates_real_csa_hca_through_host，涉及 `_create_deepseek_v4_cache_manager, test_nvfp4_cold_page_codec_accepts_real_csa_hca_lifecycle, test_nvfp4_cold_page_codec_migrates_real_csa_hca_through_host`；`tensorrt_llm/_torch/kv_cache_compression/quantization_for_cold_page/nvfp4_quantization.py` modified +225/-31 (256 lines); hunks: -21,11 +21,15; -37,11 +41,32; symbols: _Nvfp4Scales, _Nvfp4LayerLayout, _load_modelopt_nvfp4_scales, Nvfp4ColdPageQuantizationCompression，涉及 `_Nvfp4Scales, _Nvfp4LayerLayout, _load_modelopt_nvfp4_scales`；`cpp/tensorrt_llm/kernels/nvfp4ColdPageKernels.cu` modified +171/-30 (201 lines); hunks: -57,21 +57,30 @@ constexpr std::size_t kKernelParameterLimitBytes = 32764;; -87,6 +96,8 @@ struct Nvfp4ColdPageKernelParams; symbols: Nvfp4ColdPageTransform，涉及 `Nvfp4ColdPageTransform`；`tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +9/-1 (10 lines); hunks: -65,6 +65,8; -2808,8 +2810,14 @@ class KVCacheCompressionManager(BaseResourceManager):; symbols: KVCacheCompressionManager, __init__，涉及 `KVCacheCompressionManager, __init__`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +203/-1 (204 lines); hunks: -15,6 +15,7; -33,19 +34,29; symbols: _create_deepseek_v4_cache_manager, test_nvfp4_cold_page_codec_accepts_real_csa_hca_lifecycle, test_nvfp4_cold_page_codec_migrates_real_csa_hca_through_host
  - `tensorrt_llm/_torch/kv_cache_compression/quantization_for_cold_page/nvfp4_quantization.py` modified +225/-31 (256 lines); hunks: -21,11 +21,15; -37,11 +41,32; symbols: _Nvfp4Scales, _Nvfp4LayerLayout, _load_modelopt_nvfp4_scales, Nvfp4ColdPageQuantizationCompression
  - `cpp/tensorrt_llm/kernels/nvfp4ColdPageKernels.cu` modified +171/-30 (201 lines); hunks: -57,21 +57,30 @@ constexpr std::size_t kKernelParameterLimitBytes = 32764;; -87,6 +96,8 @@ struct Nvfp4ColdPageKernelParams; symbols: Nvfp4ColdPageTransform
  - `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +9/-1 (10 lines); hunks: -65,6 +65,8; -2808,8 +2810,14 @@ class KVCacheCompressionManager(BaseResourceManager):; symbols: KVCacheCompressionManager, __init__
  - `tensorrt_llm/_torch/pyexecutor/_util.py` modified +4/-1 (5 lines); hunks: -3102,7 +3102,10 @@ def create_kv_cache_compression_manager(; symbols: create_kv_cache_compression_manager
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py
@@ -15,6 +15,7 @@
+from unittest.mock import patch
@@ -33,19 +34,29 @@
+from tensorrt_llm._torch.kv_cache_compression.quantization_for_cold_page.nvfp4_quantization import (
+    Nvfp4ColdPageQuantizationCompression,
+)
+from tensorrt_llm.bindings.internal import kv_cache_compression as native_kvcc
diff -- tensorrt_llm/_torch/kv_cache_compression/quantization_for_cold_page/nvfp4_quantization.py
@@ -21,11 +21,15 @@
+    from transformers import PretrainedConfig
+    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig
-_LayerScales = tuple[tuple[float, float], tuple[float, float]]
+_ScalePair = tuple[float, float]
+_LayerScales = dict[str, _ScalePair]
-_IDENTITY_NVFP4_SCALES: _LayerScales = ((1.0, 1.0), (1.0, 1.0))
diff -- cpp/tensorrt_llm/kernels/nvfp4ColdPageKernels.cu
@@ -57,21 +57,30 @@ constexpr std::size_t kKernelParameterLimitBytes = 32764;
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +203/-1
  - runtime: `tensorrt_llm/_torch/kv_cache_compression/quantization_for_cold_page/nvfp4_quantization.py` modified +225/-31; `cpp/tensorrt_llm/kernels/nvfp4ColdPageKernels.cu` modified +171/-30; `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +9/-1; `tensorrt_llm/_torch/pyexecutor/_util.py` modified +4/-1; `tensorrt_llm/_torch/kv_cache_compression/triattention/triattention.py` modified +1/-2; `cpp/tensorrt_llm/kernels/nvfp4ColdPageKernels.h` modified +1/-1
- 验证与风险: diff 自带测试面 `cpp/tests/unit_tests/kernels/nvfp4ColdPageKernelsTest.cpp`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/_torch/executor/kv_cache/test_kv_cache_compression_manager.py`, `tests/unittest/_torch/kv_cache_compression/test_quantization_for_cold_page.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19139 - [None][fix] Complete DeepSeek-V4 Rubin BF16 dispatch and optimize MLA KV expansion

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19139
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py`；关联提交 `dc6d6631586c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+411/-45，可读 patch 560 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` modified +159/-0 (159 lines); hunks: -24,7 +24,9; -343,3 +345,160 @@ def test_deepseek_v4_o_proj(num_tokens: int, dtype_str: str):; symbols: test_deepseek_v4_o_proj, test_dsv4_q_b_dispatch, gemm, _output_projection，涉及 `test_deepseek_v4_o_proj, test_dsv4_q_b_dispatch, gemm`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` modified +39/-28 (67 lines); hunks: -12,6 +12,10; -29,7 +33,26; symbols: _q_b_proj_cute_dsl_bf16, project_sparse_attn_output, forward_sparse_attn, _fused_q_fp8_quant_enabled，涉及 `_q_b_proj_cute_dsl_bf16, project_sparse_attn_output, forward_sparse_attn`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` modified +159/-0 (159 lines); hunks: -24,7 +24,9; -343,3 +345,160 @@ def test_deepseek_v4_o_proj(num_tokens: int, dtype_str: str):; symbols: test_deepseek_v4_o_proj, test_dsv4_q_b_dispatch, gemm, _output_projection
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` modified +39/-28 (67 lines); hunks: -12,6 +12,10; -29,7 +33,26; symbols: _q_b_proj_cute_dsl_bf16, project_sparse_attn_output, forward_sparse_attn, _fused_q_fp8_quant_enabled
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py
@@ -24,7 +24,9 @@
+from tensorrt_llm._torch import cute_dsl_utils
+from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import module as dsv4
@@ -343,3 +345,160 @@ def test_deepseek_v4_o_proj(num_tokens: int, dtype_str: str):
+@pytest.mark.cpu_only
+@pytest.mark.parametrize(
+    "sm,dsl,rubin,expected",
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py
@@ -12,6 +12,10 @@
+from tensorrt_llm._torch.cute_dsl_utils import (
+    IS_CUTLASS_DSL_AVAILABLE,
+    IS_CUTLASS_DSL_RUBIN_AVAILABLE,
+)
@@ -29,7 +33,26 @@
-_q_b_proj_cute_dsl_import_ok: Optional[bool] = None
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` modified +159/-0
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` modified +39/-28
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py`, `tests/unittest/_torch/attention/test_attention_mla.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19025 - [https://nvbugs/6555619][fix] Dispatch DeepSeek-V4 FMHA epilogue-fusion kernels on SM107

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19025
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest.cpp`；关联提交 `3b4faa281a8c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+385/-0，可读 patch 393 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `cpp/tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest.cpp` added +384/-0 (384 lines); hunks: -0,0 +1,384; symbols: FmhaDsv4EpilogueFusionTest，涉及 `FmhaDsv4EpilogueFusionTest`。
- 代码 diff 细节:
  - `cpp/tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest.cpp` added +384/-0 (384 lines); hunks: -0,0 +1,384; symbols: FmhaDsv4EpilogueFusionTest
- 关键代码摘录:

```diff
diff -- cpp/tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest.cpp
@@ -0,0 +1,384 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
```

- 提取文件（未人工审阅）:
  - tests: `cpp/tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest.cpp` added +384/-0
- 验证与风险: 选中的变更文件包含测试 `cpp/tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest.cpp`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19184 - [None][feat] Rubin kernels & attention: DSV4/DSA, CuteDSL GEMM

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19184
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/indexer.py`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；关联提交 `96d0c509e34d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 45 个文件，+4021/-924，可读 patch 6828 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +7/-2 (9 lines); hunks: -781,8 +781,8 @@ def load_o_a_proj(module_name: str, module) -> None:; -1598,6 +1598,7 @@ def __init__(; symbols: load_o_a_proj, __init__，涉及 `load_o_a_proj, __init__`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/indexer.py` modified +35/-20 (55 lines); hunks: -4,6 +4,7; -129,11 +130,10 @@ def _apply_q_rope(self, q: torch.Tensor, position_ids: tor...; symbols: _apply_q_rope, _project_and_quantize_q, _is_fused_project_mxfp4_enabled，涉及 `_apply_q_rope, _project_and_quantize_q, _is_fused_project_mxfp4_enabled`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` modified +31/-18 (49 lines); hunks: -30,7 +30,7; -66,6 +66,7 @@ def calculate_reference_deepseek_v4_o_proj(; symbols: calculate_reference_deepseek_v4_o_proj, test_deepseek_v4_o_proj，涉及 `calculate_reference_deepseek_v4_o_proj, test_deepseek_v4_o_proj`；`tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +3/-0 (3 lines); hunks: -697,6 +697,7 @@ def fake_decoder_layer_init(self, model_config, *_args, **_k...; -715,6 +716,8 @@ def fake_decoder_layer_init(self, model_config, *_args, **_k...; symbols: fake_decoder_layer_init，涉及 `fake_decoder_layer_init`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +7/-2 (9 lines); hunks: -781,8 +781,8 @@ def load_o_a_proj(module_name: str, module) -> None:; -1598,6 +1598,7 @@ def __init__(; symbols: load_o_a_proj, __init__
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/indexer.py` modified +35/-20 (55 lines); hunks: -4,6 +4,7; -129,11 +130,10 @@ def _apply_q_rope(self, q: torch.Tensor, position_ids: tor...; symbols: _apply_q_rope, _project_and_quantize_q, _is_fused_project_mxfp4_enabled
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` modified +31/-18 (49 lines); hunks: -30,7 +30,7; -66,6 +66,7 @@ def calculate_reference_deepseek_v4_o_proj(; symbols: calculate_reference_deepseek_v4_o_proj, test_deepseek_v4_o_proj
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +3/-0 (3 lines); hunks: -697,6 +697,7 @@ def fake_decoder_layer_init(self, model_config, *_args, **_k...; -715,6 +716,8 @@ def fake_decoder_layer_init(self, model_config, *_args, **_k...; symbols: fake_decoder_layer_init
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -781,8 +781,8 @@ def load_o_a_proj(module_name: str, module) -> None:
-            # Skip the BF16 dequant when the destination is FP8 (the cute_dsl
-            # FP8 BMM path on SM100 consumes the native FP8 weight directly).
+            # Skip BF16 dequant when the architecture-specific CuTe DSL BMM
+            # consumes the native FP8 weight directly.
@@ -1598,6 +1598,7 @@ def __init__(
+            use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm,
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/indexer.py
@@ -4,6 +4,7 @@
+import os
@@ -129,11 +130,10 @@ def _apply_q_rope(self, q: torch.Tensor, position_ids: torch.Tensor) -> torch.Te
-    def _project_and_quantize_q(
-        self, qr: torch.Tensor, position_ids: torch.Tensor
-    ) -> Tuple[torch.Tensor, torch.Tensor]:
-        """Project and quantize Q, using the fused MXFP4 path when supported."""
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py
@@ -30,7 +30,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +7/-2; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/indexer.py` modified +35/-20
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py` modified +31/-18; `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +3/-0
- 验证与风险: diff 自带测试面 `cpp/tests/unit_tests/common/attentionWorkspaceTest.cpp`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_o_proj.py`, `tests/unittest/_torch/attention/sparse/dsa/test_indexer_gvr_prior.py`, `tests/unittest/_torch/attention/sparse/dsa/test_metadata_topk_init.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19305 - [None][feat] NVFP4 MLA residual switch for DeepSeek-V4

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19305
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py`；关联提交 `45f2ef17aca4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+44/-21，可读 patch 264 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +27/-15 (42 lines); hunks: -53,7 +53,7; -98,6 +98,7 @@ def get_token_bytes(; symbols: get_token_bytes, _estimate_non_sliding_attn_size_per_token, _get_attn_bytes_per_token，涉及 `get_token_bytes, _estimate_non_sliding_attn_size_per_token, _get_attn_bytes_per_token`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py` modified +12/-1 (13 lines); hunks: -1,6 +1,7; -59,6 +60,13 @@ class KVCacheDtype(IntEnum):; symbols: KVCacheDtype, get_nvfp4_compress_residual_dim, resolve_kv_cache_dtype, __init__，涉及 `KVCacheDtype, get_nvfp4_compress_residual_dim, resolve_kv_cache_dtype`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +5/-5 (10 lines); hunks: -34,7 +34,7; -344,7 +344,7 @@ def sparse_attn_predict(; symbols: sparse_attn_predict，涉及 `sparse_attn_predict`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +27/-15 (42 lines); hunks: -53,7 +53,7; -98,6 +98,7 @@ def get_token_bytes(; symbols: get_token_bytes, _estimate_non_sliding_attn_size_per_token, _get_attn_bytes_per_token
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py` modified +12/-1 (13 lines); hunks: -1,6 +1,7; -59,6 +60,13 @@ class KVCacheDtype(IntEnum):; symbols: KVCacheDtype, get_nvfp4_compress_residual_dim, resolve_kv_cache_dtype, __init__
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +5/-5 (10 lines); hunks: -34,7 +34,7; -344,7 +344,7 @@ def sparse_attn_predict(; symbols: sparse_attn_predict
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py
@@ -53,7 +53,7 @@
-from .compressor import NVFP4_COMPRESS_RESIDUAL_DIM, KVCacheDtype
+from .compressor import KVCacheDtype, get_nvfp4_compress_residual_dim
@@ -98,6 +98,7 @@ def get_token_bytes(
+    nvfp4_residual_dim: int | None = None,
@@ -142,7 +143,9 @@ def get_token_bytes(
-        storage_dim = attn_dim + NVFP4_COMPRESS_RESIDUAL_DIM
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py
@@ -1,6 +1,7 @@
+import os
@@ -59,6 +60,13 @@ class KVCacheDtype(IntEnum):
+def get_nvfp4_compress_residual_dim() -> int:
+    """Resolve the NVFP4 COMPRESS layout from the MLA residual startup switch."""
+    if os.environ.get("TRTLLM_NVFP4_MLA_RESIDUAL_QUANTIZATION", "1") == "1":
+        return NVFP4_COMPRESS_RESIDUAL_DIM
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py
@@ -34,7 +34,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +27/-15; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py` modified +12/-1; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +5/-5
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19424 - [None][test] Disable ctx overlap scheduler for deepseek-v4-pro con8 disagg config

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19424
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml`；关联提交 `83624baf69fa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 7 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -103,5 +103,5 @@ worker_config:。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -103,5 +103,5 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml
@@ -103,5 +103,5 @@ worker_config:
-    disable_overlap_scheduler: false
+    disable_overlap_scheduler: true
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +1/-1
- 验证与风险: diff 自带测试面 `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19502 - [TRTLLM-16283][feat] Prepare DeepSeek V4 attention for sparse KV offload

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19502
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/offload.py` 等 9 个文件；关联提交 `cc7175930354`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+2917/-21，可读 patch 3245 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py` added +936/-0 (936 lines); hunks: -0,0 +1,936; symbols: _metadata, test_sparse_offload_rejects_configuration_before_allocation, test_sparse_offload_disabled_allocates_nothing, test_sparse_offload_stage_without_local_csa_allocates_nothing，涉及 `_metadata, test_sparse_offload_rejects_configuration_before_allocation, test_sparse_offload_disabled_allocates_nothing`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_kernels.py` added +484/-0 (484 lines); hunks: -0,0 +1,484; symbols: _cuda_tensor, _selection_reference, _merge_reference, test_select_history_pages_boundaries，涉及 `_cuda_tensor, _selection_reference, _merge_reference`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py` modified +467/-2 (469 lines); hunks: -55,6 +55,9 @@ def _deepseek_v4_local_to_global_kernel(; -92,6 +95,10 @@ def _deepseek_v4_local_to_global_kernel(; symbols: _deepseek_v4_local_to_global_kernel, deepseek_v4_local_to_global_indices，涉及 `_deepseek_v4_local_to_global_kernel, deepseek_v4_local_to_global_indices`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +378/-1 (379 lines); hunks: -15,13 +15,16; -38,6 +41,10; symbols: _SparseRuntime, __init__, is_sparse, get_layer_group_id，涉及 `_SparseRuntime, __init__, is_sparse`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py` added +936/-0 (936 lines); hunks: -0,0 +1,936; symbols: _metadata, test_sparse_offload_rejects_configuration_before_allocation, test_sparse_offload_disabled_allocates_nothing, test_sparse_offload_stage_without_local_csa_allocates_nothing
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_kernels.py` added +484/-0 (484 lines); hunks: -0,0 +1,484; symbols: _cuda_tensor, _selection_reference, _merge_reference, test_select_history_pages_boundaries
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py` modified +467/-2 (469 lines); hunks: -55,6 +55,9 @@ def _deepseek_v4_local_to_global_kernel(; -92,6 +95,10 @@ def _deepseek_v4_local_to_global_kernel(; symbols: _deepseek_v4_local_to_global_kernel, deepseek_v4_local_to_global_indices
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +378/-1 (379 lines); hunks: -15,13 +15,16; -38,6 +41,10; symbols: _SparseRuntime, __init__, is_sparse, get_layer_group_id
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +357/-16 (373 lines); hunks: -16,18 +16,20; -46,6 +48,8; symbols: __init__, _add_layer, copy_batch_sliding_block_tables
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py
@@ -0,0 +1,936 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_kernels.py
@@ -0,0 +1,484 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py
@@ -55,6 +55,9 @@ def _deepseek_v4_local_to_global_kernel(
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py` added +936/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_kernels.py` added +484/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +378/-1
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py` modified +467/-2; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +357/-16; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` modified +124/-0; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/offload.py` added +88/-0; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +25/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_kernels.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py`, `tests/unittest/llmapi/test_llm_args.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19213 - [None][fix] Scope KVCM warmup capacity constraints to DeepSeek V4

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19213
- 状态/时间: merged / 2026-10-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`；关联提交 `af645b780699`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+188/-67，可读 patch 424 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +80/-6 (86 lines); hunks: -370,7 +370,13 @@ def test_sparse_offload_cache_roles(; -452,6 +458,70 @@ def test_typical_seq_len_preserves_deepseek_v4_fallback(; symbols: test_sparse_offload_cache_roles, test_typical_seq_len_preserves_deepseek_v4_fallback, test_build_cache_config_long_decode_constraint, test_cache_size_estimation_uses_model_attention_layer_count，涉及 `test_sparse_offload_cache_roles, test_typical_seq_len_preserves_deepseek_v4_fallback, test_build_cache_config_long_decode_constraint`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +31/-1 (32 lines); hunks: -47,10 +47,12; -1062,7 +1064,7 @@ def _get_max_tokens_from_quota(self, quota: int) -> float:; symbols: _get_max_tokens_from_quota, _build_cache_config, _add_layer, _init_indexer_dtype，涉及 `_get_max_tokens_from_quota, _build_cache_config, _add_layer`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +80/-6 (86 lines); hunks: -370,7 +370,13 @@ def test_sparse_offload_cache_roles(; -452,6 +458,70 @@ def test_typical_seq_len_preserves_deepseek_v4_fallback(; symbols: test_sparse_offload_cache_roles, test_typical_seq_len_preserves_deepseek_v4_fallback, test_build_cache_config_long_decode_constraint, test_cache_size_estimation_uses_model_attention_layer_count
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +31/-1 (32 lines); hunks: -47,10 +47,12; -1062,7 +1064,7 @@ def _get_max_tokens_from_quota(self, quota: int) -> float:; symbols: _get_max_tokens_from_quota, _build_cache_config, _add_layer, _init_indexer_dtype
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py
@@ -370,7 +370,13 @@ def test_sparse_offload_cache_roles(
-    manager._max_draft_len = 0
+    manager.max_seq_len = 1024
+    manager.max_batch_size = 2
+    manager.is_estimating_kv_cache = False
+    manager.max_cuda_graph_batch_size = None
+    manager.max_attention_window_vec = [None] * len(pp_layers)
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py
@@ -47,10 +47,12 @@
+    BatchDesc,
+    KVCacheDesc,
@@ -1062,7 +1064,7 @@ def _get_max_tokens_from_quota(self, quota: int) -> float:
-        Add DeepSeek-V4 layers to the cache config.
+        Add DeepSeek-V4 layers and warmup constraints to the cache config.
@@ -1213,9 +1215,37 @@ def _add_layer(
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +80/-6
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +31/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19727 - [TRTLLM-16621][feat] Support DeepSeek-V4.1-Flash

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19727
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.cu`, `cpp/tensorrt_llm/kernels/deepseekV4QNormKernel.h`, `cpp/tensorrt_llm/thop/deepseekV4QNormOp.cpp`, `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseek_v41_processor.py` 等 34 个文件；关联提交 `16df7eaf251a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 262 个文件，+54974/-1547，可读 patch 43948 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` added +2568/-0 (2568 lines)；`tensorrt_llm/_torch/configs/deepseek_v41.py` added +1314/-0 (1314 lines); hunks: -0,0 +1,1314; symbols: DeepseekV41LayerDescriptor, to_dump_dict, build_layer_descriptors, DeepseekV41QuantRole，涉及 `DeepseekV41LayerDescriptor, to_dump_dict, build_layer_descriptors`；`tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` added +638/-0 (638 lines); hunks: -0,0 +1,638; symbols: _to_json, _reject_image_content, _message_content_to_text, _split_tool_name，涉及 `_to_json, _reject_image_content, _message_content_to_text`；`tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` added +576/-0 (576 lines); hunks: -0,0 +1,576; symbols: _DummyTokenizer, encode, test_thinking_mode_emits_the_numeric_reasoning_effort_preamble_by_default, test_chat_mode_emits_no_reasoning_effort_preamble，涉及 `_DummyTokenizer, encode, test_thinking_mode_emits_the_numeric_reasoning_effort_preamble_by_default`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` added +2568/-0 (2568 lines)
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` added +1314/-0 (1314 lines); hunks: -0,0 +1,1314; symbols: DeepseekV41LayerDescriptor, to_dump_dict, build_layer_descriptors, DeepseekV41QuantRole
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` added +638/-0 (638 lines); hunks: -0,0 +1,638; symbols: _to_json, _reject_image_content, _message_content_to_text, _split_tool_name
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` added +576/-0 (576 lines); hunks: -0,0 +1,576; symbols: _DummyTokenizer, encode, test_thinking_mode_emits_the_numeric_reasoning_effort_preamble_by_default, test_chat_mode_emits_no_reasoning_effort_preamble
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +473/-63 (536 lines); hunks: -31,9 +31,10; -149,12 +150,44 @@ def weight_dequant(x: torch.Tensor, s: torch.Tensor, block...; symbols: weight_dequant, _deepseek_v4_layer_compress_ratio, _deepseek_v4_pos_embd_params, _rename_deepseek_v4_ffn_subkey
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/configs/deepseek_v41.py
@@ -0,0 +1,1314 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""In-tree config for DeepSeek-V4.1 ("deepseek_v41") checkpoints.
+DeepSeek-V4.1 is **not** a config-compatible variant of DeepSeek-V4. Reusing
+:class:`~tensorrt_llm._torch.configs.deepseekv4.DeepseekV4Config` for it builds a
+silently wrong network, so this module ships a separate config family:
diff -- tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py
@@ -0,0 +1,638 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/llmapi/test_deepseek_v41_tokenizer.py
@@ -0,0 +1,576 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` added +2568/-0; `tensorrt_llm/_torch/configs/deepseek_v41.py` added +1314/-0; `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` added +638/-0; `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +473/-63; `tensorrt_llm/_torch/models/deepseek_v41_processor.py` added +387/-0
  - tests: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` added +576/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` added +302/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py` added +282/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20054 - [None][chore] Update trtllm-gen FMHA artifacts

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20054
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tests/unit_tests/kernels/fmhaDsv4EpilogueFusionTest.cpp`；关联提交 `8fb3037883f6`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3000 个文件，+6074/-5612，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp` modified +40/-9 (49 lines)；`cpp/tensorrt_llm/common/attentionOp.cpp` modified +3/-4 (7 lines)；`cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCausalP32VarSeqQ256Kv128PersistentContext.cubin.tar.zst` modified +2/-2 (4 lines)；`cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCausalP32VarSeqQ256Kv128StaticContext.cubin.tar.zst` modified +2/-2 (4 lines)。
- 代码 diff 细节:
  - `cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp` modified +40/-9 (49 lines)
  - `cpp/tensorrt_llm/common/attentionOp.cpp` modified +3/-4 (7 lines)
  - `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCausalP32VarSeqQ256Kv128PersistentContext.cubin.tar.zst` modified +2/-2 (4 lines)
  - `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCausalP32VarSeqQ256Kv128StaticContext.cubin.tar.zst` modified +2/-2 (4 lines)
  - `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp` modified +40/-9; `cpp/tensorrt_llm/common/attentionOp.cpp` modified +3/-4; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCausalP32VarSeqQ256Kv128PersistentContext.cubin.tar.zst` modified +2/-2; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCausalP32VarSeqQ256Kv128StaticContext.cubin.tar.zst` modified +2/-2; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2; `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCustomP32MultiCtasKvCgaVarSeqQ32Kv128StaticSwapsAbForGen.cubin.tar.zst` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `cpp/tensorrt_llm/kernels/fmhaDispatcher.cpp`, `cpp/tensorrt_llm/common/attentionOp.cpp`, `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100aKernel_QE4m3KvE2m1OBfloat16H128PagedKvCausalP32VarSeqQ256Kv128PersistentContext.cubin.tar.zst`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20191 - [TRTLLM-16460][fix] deepseek_v4 tokenizer: do not deep-copy the OpenAI server's pending media loads

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20191
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`；关联提交 `4290a08bd444`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+40/-1，可读 patch 52 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +37/-0 (37 lines); hunks: -447,3 +447,40 @@ def test_deepseek_v4_server_chat_template_path_forwards_too...; symbols: test_deepseek_v4_server_chat_template_path_forwards_tools, test_deepseek_v4_server_chat_template_path_leaves_pending_media_alone, pending_image_load，涉及 `test_deepseek_v4_server_chat_template_path_forwards_tools, test_deepseek_v4_server_chat_template_path_leaves_pending_media_alone, pending_image_load`；`tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` modified +3/-1 (4 lines); hunks: -159,7 +159,9 @@ def _find_last_user_index(messages: list[dict[str, Any]]) ->...; symbols: _find_last_user_index, _merge_tool_messages，涉及 `_find_last_user_index, _merge_tool_messages`。
- 代码 diff 细节:
  - `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +37/-0 (37 lines); hunks: -447,3 +447,40 @@ def test_deepseek_v4_server_chat_template_path_forwards_too...; symbols: test_deepseek_v4_server_chat_template_path_forwards_tools, test_deepseek_v4_server_chat_template_path_leaves_pending_media_alone, pending_image_load
  - `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` modified +3/-1 (4 lines); hunks: -159,7 +159,9 @@ def _find_last_user_index(messages: list[dict[str, Any]]) ->...; symbols: _find_last_user_index, _merge_tool_messages
- 关键代码摘录:

```diff
diff -- tests/unittest/llmapi/test_deepseek_v4_tokenizer.py
@@ -447,3 +447,40 @@ def test_deepseek_v4_server_chat_template_path_forwards_tools():
+def test_deepseek_v4_server_chat_template_path_leaves_pending_media_alone():
+    """An image chat request reaches the renderer as the OpenAI server parsed it.
+    That is the text (with the model's image placeholder already inserted) plus a "media" list
+    of pending loads, which are coroutines and cannot be deep-copied. The renderer must neither
+    copy nor consume them; the server awaits them after rendering.
+    """
diff -- tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py
@@ -159,7 +159,9 @@ def _find_last_user_index(messages: list[dict[str, Any]]) -> int:
-        message = copy.deepcopy(message)
+        # A message parsed by the OpenAI server carries its pending media loads (coroutines,
+        # which cannot be deep-copied) under "media"; the renderer never reads them.
+        message = copy.deepcopy({key: value for key, value in message.items() if key != "media"})
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +37/-0
  - runtime: `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` modified +3/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20233 - [https://nvbugs/6919428][fix] Keep DeepSeek-V4 TP decode all-reduces off NCCL

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20233
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；关联提交 `bf0e298f11ec`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+261/-6，可读 patch 310 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +10/-5 (15 lines); hunks: -1714,8 +1714,12 @@ def __init__(; -1962,8 +1966,6 @@ def __init__(; symbols: __init__，涉及 `__init__`；`tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +251/-1 (252 lines); hunks: -39,6 +39,7; -57,7 +58,7; symbols: fake_decoder_layer_init, _RecordingAllReduce, __init__, __call__，涉及 `fake_decoder_layer_init, _RecordingAllReduce, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +10/-5 (15 lines); hunks: -1714,8 +1714,12 @@ def __init__(; -1962,8 +1966,6 @@ def __init__(; symbols: __init__
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +251/-1 (252 lines); hunks: -39,6 +39,7; -57,7 +58,7; symbols: fake_decoder_layer_init, _RecordingAllReduce, __init__, __call__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -1714,8 +1714,12 @@ def __init__(
+            # The dtype lets AUTO route a multi-node TP group to MNNVL AllReduce;
+            # without it the reduction always takes the NCCL path.
-                mapping=model_config.mapping, strategy=model_config.allreduce_strategy
+                mapping=model_config.mapping,
+                strategy=model_config.allreduce_strategy,
+                dtype=config.torch_dtype,
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv4.py
@@ -39,6 +39,7 @@
+from tensorrt_llm._torch.distributed import AllReduceParams
@@ -57,7 +58,7 @@
-from tensorrt_llm.functional import PositionEmbeddingType, RotaryScalingType
+from tensorrt_llm.functional import AllReduceStrategy, PositionEmbeddingType, RotaryScalingType
@@ -777,6 +778,255 @@ def fake_decoder_layer_init(self, model_config, *_args, **_kwargs):
+class _RecordingAllReduce:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +10/-5
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +251/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19275 - [TRTLLM-14558][chore] Split cute_dsl_kernels/ into the domain kernel trees and consolidate the thop unit tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19275
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/kernels/rubin/dsv4_qb_fusion/__init__.py`, `tensorrt_llm/_torch/attention/kernels/rubin/dsv4_qb_fusion/clc_tile_scheduler.py`, `tensorrt_llm/_torch/attention/kernels/rubin/dsv4_qb_fusion/kernel.py`；关联提交 `c14609482b20`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 299 个文件，+1076/-645，可读 patch 3139 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/kernels/__init__.py` renamed +7/-17 (24 lines); hunks: -12,22 +12,12；`tensorrt_llm/_torch/moe/kernels/__init__.py` added +23/-0 (23 lines); hunks: -0,0 +1,23；`tensorrt_llm/_torch/visual_gen/kernels/__init__.py` added +23/-0 (23 lines); hunks: -0,0 +1,23；`tensorrt_llm/_torch/attention/kernels/blackwell/dspark/__init__.py` added +19/-0 (19 lines); hunks: -0,0 +1,19。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/kernels/__init__.py` renamed +7/-17 (24 lines); hunks: -12,22 +12,12
  - `tensorrt_llm/_torch/moe/kernels/__init__.py` added +23/-0 (23 lines); hunks: -0,0 +1,23
  - `tensorrt_llm/_torch/visual_gen/kernels/__init__.py` added +23/-0 (23 lines); hunks: -0,0 +1,23
  - `tensorrt_llm/_torch/attention/kernels/blackwell/dspark/__init__.py` added +19/-0 (19 lines); hunks: -0,0 +1,19
  - `tensorrt_llm/_torch/attention/kernels/rubin/__init__.py` added +19/-0 (19 lines); hunks: -0,0 +1,19
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/kernels/__init__.py
@@ -12,22 +12,12 @@
+"""Architecture-neutral home for kernels with no single owning module layer.
-from ..cuda_tile_utils import IS_CUDA_TILE_AVAILABLE
+Kernels whose consumers span more than one module layer, or which have no
+module layer at all, live here; anything owned by exactly one layer lives
+beside that layer instead (attention/kernels, moe/kernels, ...).
-if IS_CUDA_TILE_AVAILABLE:
diff -- tensorrt_llm/_torch/moe/kernels/__init__.py
@@ -0,0 +1,23 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/visual_gen/kernels/__init__.py
@@ -0,0 +1,23 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/kernels/__init__.py` renamed +7/-17; `tensorrt_llm/_torch/moe/kernels/__init__.py` added +23/-0; `tensorrt_llm/_torch/visual_gen/kernels/__init__.py` added +23/-0; `tensorrt_llm/_torch/attention/kernels/blackwell/dspark/__init__.py` added +19/-0; `tensorrt_llm/_torch/attention/kernels/rubin/__init__.py` added +19/-0; `tensorrt_llm/_torch/kernels/blackwell/__init__.py` added +19/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/kernels/__init__.py`, `tensorrt_llm/_torch/moe/kernels/__init__.py`, `tensorrt_llm/_torch/visual_gen/kernels/__init__.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20680 - [None][test] Add Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash and GLM-5.3-Flash perf-sanity cases; reset perf-sanity timeouts

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20680
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`；关联提交 `e9d64fd54d5b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+514/-85，可读 patch 822 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +154/-0 (154 lines); hunks: -0,0 +1,154；`tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +154/-0 (154 lines); hunks: -0,0 +1,154
  - `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml
@@ -0,0 +1,154 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# DeepSeek-V4.1-Flash NVFP4, AgentX agentic trace replay, disaggregated (GB300).
+# The "middle" point of the AgentX Pareto (published row r28-mid):
+#   2 x DEP2 ctx + 1 x DEP16 gen (batch 16, DSpark k=5, MegaMoE CuTe DSL),
diff -- tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml
@@ -0,0 +1,102 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# DeepSeek-V4.1-Flash NVFP4 on one 4xGB300 tray, 8k/1k, embedded DSpark k=5.
+# Two shapes, the same ones the CI accuracy gate
+# TestDeepSeekV41::test_gsm8k_dspark[nvfp4-tp4 / nvfp4-dp4] runs: TEP4
+# (attention TP) at low concurrency and DEP4 (attention DP) at high
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +154/-0; `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` added +102/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20119 - [https://nvbugs/6796296][fix] Pad DSv4 NVFP4 compressed FP8 scratch by one FMHA KV tile

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20119
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py`；关联提交 `36d8aef55e4f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+32/-11，可读 patch 83 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +32/-10 (42 lines); hunks: -43,6 +43,31; -399,16 +424,15 @@ def sparse_attn_predict(; symbols: _alloc_nvfp4_compress_fp8_scratch, DeepseekV4TrtllmAttention, sparse_attn_predict，涉及 `_alloc_nvfp4_compress_fp8_scratch, DeepseekV4TrtllmAttention, sparse_attn_predict`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +32/-10 (42 lines); hunks: -43,6 +43,31; -399,16 +424,15 @@ def sparse_attn_predict(; symbols: _alloc_nvfp4_compress_fp8_scratch, DeepseekV4TrtllmAttention, sparse_attn_predict
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py
@@ -43,6 +43,31 @@
+# The trtllm-gen DSv4 dynamic sparse MLA FMHA can read its aux KV pool up to one KV tile
+# (tileSizeKv, 128 rows) past the rows named in the sparse indices. With FP8 KV the aux pool
+# is the whole compressed KV pool, so those reads stay inside it; with NVFP4 KV it is the
+# per-call FP8 scratch below, which is sized to the batch.
+_SPARSE_MLA_FMHA_KV_TILE_SIZE = 128
+def _alloc_nvfp4_compress_fp8_scratch(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +32/-10
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19961 - [None][feat] DeepSeek V4 / DSpark optimizations on Rubin

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19961
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py`, `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_q_b_fusion.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；关联提交 `d7e0ecac925d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+1799/-194，可读 patch 2571 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +4/-1 (5 lines); hunks: -2921,7 +2921,10 @@ def get_model_defaults(cls, llm_args: "TorchLlmArgs") ->...; symbols: get_model_defaults, get_preferred_kv_cache_manager_version，涉及 `get_model_defaults, get_preferred_kv_cache_manager_version`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` modified +339/-53 (392 lines); hunks: -11,6 +11,7; -99,6 +100,9 @@ def initialize_sparse_attn(self) -> None:; symbols: initialize_sparse_attn, _create_dsv4_epilogue_buffers, _uses_rubin_dsv4_o_b_proj_out, _rubin_dsv4_o_b_proj_out，涉及 `initialize_sparse_attn, _create_dsv4_epilogue_buffers, _uses_rubin_dsv4_o_b_proj_out`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_q_b_fusion.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_q_b_gemm_cu_seqlens_per_phase, test_q_b_gemm_cu_seqlens_absent_without_dsa_metadata，涉及 `test_q_b_gemm_cu_seqlens_per_phase, test_q_b_gemm_cu_seqlens_absent_without_dsa_metadata`；`tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +16/-3 (19 lines); hunks: -168,7 +168,8 @@ def test_deepseek_v4_kv_cache_defaults_and_v2_preference(mon...; -183,10 +184,21 @@ def test_deepseek_v4_hopper_uses_fp8_ds_mla_defaults(monke...; symbols: test_deepseek_v4_kv_cache_defaults_and_v2_preference, test_deepseek_v4_hopper_uses_fp8_ds_mla_defaults, test_deepseek_v4_sm107_enables_cute_dsl_blockscaling_mm, test_deepseek_v4_fp8_ds_mla_uses_256_token_blocks，涉及 `test_deepseek_v4_kv_cache_defaults_and_v2_preference, test_deepseek_v4_hopper_uses_fp8_ds_mla_defaults, test_deepseek_v4_sm107_enables_cute_dsl_blockscaling_mm`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +4/-1 (5 lines); hunks: -2921,7 +2921,10 @@ def get_model_defaults(cls, llm_args: "TorchLlmArgs") ->...; symbols: get_model_defaults, get_preferred_kv_cache_manager_version
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` modified +339/-53 (392 lines); hunks: -11,6 +11,7; -99,6 +100,9 @@ def initialize_sparse_attn(self) -> None:; symbols: initialize_sparse_attn, _create_dsv4_epilogue_buffers, _uses_rubin_dsv4_o_b_proj_out, _rubin_dsv4_o_b_proj_out
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_q_b_fusion.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_q_b_gemm_cu_seqlens_per_phase, test_q_b_gemm_cu_seqlens_absent_without_dsa_metadata
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +16/-3 (19 lines); hunks: -168,7 +168,8 @@ def test_deepseek_v4_kv_cache_defaults_and_v2_preference(mon...; -183,10 +184,21 @@ def test_deepseek_v4_hopper_uses_fp8_ds_mla_defaults(monke...; symbols: test_deepseek_v4_kv_cache_defaults_and_v2_preference, test_deepseek_v4_hopper_uses_fp8_ds_mla_defaults, test_deepseek_v4_sm107_enables_cute_dsl_blockscaling_mm, test_deepseek_v4_fp8_ds_mla_uses_256_token_blocks
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -2921,7 +2921,10 @@ def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> dict:
-        return {"kv_cache_config": kv_cache_defaults}
+        return {
+            "kv_cache_config": kv_cache_defaults,
+            "use_cute_dsl_blockscaling_mm": get_sm_version() == 107,
+        }
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py
@@ -11,6 +11,7 @@
+from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
@@ -99,6 +100,9 @@ def initialize_sparse_attn(self) -> None:
+    # Unit FP8 Q scale for the fused Q paths. Allocated here, not on first use, so
+    # a first forward under CUDA graph capture never issues an H2D copy.
+    self.register_buffer("_quant_scale_qkv", torch.ones(1, dtype=torch.float32), persistent=False)
@@ -232,14 +236,131 @@ def _create_dsv4_epilogue_buffers(
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_q_b_fusion.py
@@ -0,0 +1,51 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +4/-1; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` modified +339/-53
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_q_b_fusion.py` added +51/-0; `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +16/-3
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_q_b_fusion.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20209 - [None][feat] Add the PrimTS native sparse MLA FMHA for DeepSeek-V4 generation and enable it by default on SM100

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20209
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py`；关联提交 `178ac92fed31`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 64 个文件，+11539/-1224，可读 patch 17286 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py` added +1477/-0 (1477 lines); hunks: -0,0 +1,1477; symbols: _strict_precompile_workers, _skip_unless_toolchain, test_registry_entry_is_default_before_fallback, test_sm103_stays_on_the_fallback_until_qualified，涉及 `_strict_precompile_workers, _skip_unless_toolchain, test_registry_entry_is_default_before_fallback`；`tensorrt_llm/_torch/attention/backends/prims_ts/q_token_kv_block_sparse_metadata.py` modified +161/-118 (279 lines); hunks: -25,11 +25,12; -189,6 +190,7 @@ class _PrimsTSQTokenKvBlockSparseWorkspaceLayout:; symbols: _PrimsTSQTokenKvBlockSparseWorkspaceLayout, _PrimsTSQTokenKvBlockSparseMetadataPlan, run，涉及 `_PrimsTSQTokenKvBlockSparseWorkspaceLayout, _PrimsTSQTokenKvBlockSparseMetadataPlan, run`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` modified +43/-2 (45 lines); hunks: -241,6 +241,18 @@ def __post_init__(self):; -309,6 +321,28 @@ def __post_init__(self):; symbols: __post_init__, prepare_for_deepseek_v4_indices, _prepare_deepseek_v4_indices_compiled，涉及 `__post_init__, prepare_for_deepseek_v4_indices, _prepare_deepseek_v4_indices_compiled`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` modified +6/-0 (6 lines); hunks: -48,6 +48,12; symbols: _strict_precompile_workers, Scenario，涉及 `_strict_precompile_workers, Scenario`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py` added +1477/-0 (1477 lines); hunks: -0,0 +1,1477; symbols: _strict_precompile_workers, _skip_unless_toolchain, test_registry_entry_is_default_before_fallback, test_sm103_stays_on_the_fallback_until_qualified
  - `tensorrt_llm/_torch/attention/backends/prims_ts/q_token_kv_block_sparse_metadata.py` modified +161/-118 (279 lines); hunks: -25,11 +25,12; -189,6 +190,7 @@ class _PrimsTSQTokenKvBlockSparseWorkspaceLayout:; symbols: _PrimsTSQTokenKvBlockSparseWorkspaceLayout, _PrimsTSQTokenKvBlockSparseMetadataPlan, run
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` modified +43/-2 (45 lines); hunks: -241,6 +241,18 @@ def __post_init__(self):; -309,6 +321,28 @@ def __post_init__(self):; symbols: __post_init__, prepare_for_deepseek_v4_indices, _prepare_deepseek_v4_indices_compiled
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` modified +6/-0 (6 lines); hunks: -48,6 +48,12; symbols: _strict_precompile_workers, Scenario
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py
@@ -0,0 +1,1477 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Tests for the PrimTS native sparse MLA FMHA library (DeepSeek-V4, SM100)."""
+import gc
+import math
+from types import SimpleNamespace
diff -- tensorrt_llm/_torch/attention/backends/prims_ts/q_token_kv_block_sparse_metadata.py
@@ -25,11 +25,12 @@
-directly. Q2--Q8 radix-sort at most ``G * (topk + 1)`` selected/tail IDs,
-segmented-OR equal-key memberships, and emit only unique pages; work and
-temporary storage are independent of the model context length. On SM90 and
-newer, the metadata grid releases the prepared attention grid through
-programmatic dependent launch (PDL).
+directly. Q2--Q8 union at most ``G * (topk + 1)`` selected/tail IDs using a
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py
@@ -241,6 +241,18 @@ def __post_init__(self):
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py` added +1477/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` modified +6/-0
  - runtime: `tensorrt_llm/_torch/attention/backends/prims_ts/q_token_kv_block_sparse_metadata.py` modified +161/-118; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` modified +43/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21051 - [None][fix] DeepSeek renderers: tools join the leading system message; V4.1 renders developer as system

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21051
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`；关联提交 `32d8adad8625`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+165/-6，可读 patch 226 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: _DummyTokenizer, test_tools_argument_joins_the_leading_system_message, test_tools_argument_follows_the_system_prompt, test_tools_argument_without_a_system_message_gets_one，涉及 `_DummyTokenizer, test_tools_argument_joins_the_leading_system_message, test_tools_argument_follows_the_system_prompt`；`tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +49/-0 (49 lines); hunks: -335,6 +335,35 @@ def test_tools_argument_is_folded_into_a_leading_system_mes...; -464,6 +493,26 @@ def _load_vendor_encoding():; symbols: test_tools_argument_is_folded_into_a_leading_system_message, test_tools_argument_joins_the_leading_system_message, test_developer_message_renders_as_a_system_message, render，涉及 `test_tools_argument_is_folded_into_a_leading_system_message, test_tools_argument_joins_the_leading_system_message, test_developer_message_renders_as_a_system_message`；`tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +24/-0 (24 lines); hunks: -484,3 +484,27 @@ async def pending_image_load():; symbols: pending_image_load, test_deepseek_v4_tools_argument_joins_the_leading_system_message，涉及 `pending_image_load, test_deepseek_v4_tools_argument_joins_the_leading_system_message`；`tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-3 (17 lines); hunks: -43,7 +43,8; -616,9 +617,19 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template，涉及 `apply_chat_template`。
- 代码 diff 细节:
  - `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: _DummyTokenizer, test_tools_argument_joins_the_leading_system_message, test_tools_argument_follows_the_system_prompt, test_tools_argument_without_a_system_message_gets_one
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +49/-0 (49 lines); hunks: -335,6 +335,35 @@ def test_tools_argument_is_folded_into_a_leading_system_mes...; -464,6 +493,26 @@ def _load_vendor_encoding():; symbols: test_tools_argument_is_folded_into_a_leading_system_message, test_tools_argument_joins_the_leading_system_message, test_developer_message_renders_as_a_system_message, render
  - `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +24/-0 (24 lines); hunks: -484,3 +484,27 @@ async def pending_image_load():; symbols: pending_image_load, test_deepseek_v4_tools_argument_joins_the_leading_system_message
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-3 (17 lines); hunks: -43,7 +43,8; -616,9 +617,19 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template
  - `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` modified +7/-2 (9 lines); hunks: -53,8 +53,13 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template
- 关键代码摘录:

```diff
diff -- tests/unittest/llmapi/test_deepseek_v32_tokenizer.py
@@ -0,0 +1,62 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/llmapi/test_deepseek_v41_tokenizer.py
@@ -335,6 +335,35 @@ def test_tools_argument_is_folded_into_a_leading_system_message():
+def test_tools_argument_joins_the_leading_system_message():
+    """Tools render after the leading system message's content, in one system block."""
+    tokenizer = DeepseekV41Tokenizer(_DummyTokenizer())
+    conversation = [
+        {"role": "system", "content": "You are terse."},
+        {"role": "user", "content": "weather?"},
diff -- tests/unittest/llmapi/test_deepseek_v4_tokenizer.py
@@ -484,3 +484,27 @@ async def pending_image_load():
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` added +62/-0; `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +49/-0; `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +24/-0
  - runtime: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-3; `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` modified +7/-2; `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` modified +7/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21080 - [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21080
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`；关联提交 `1c661a0927b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+1315/-15，可读 patch 1477 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +6/-1 (7 lines); hunks: -10,7 +10,9; -49,6 +51,7 @@ server_configs:。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +6/-1 (7 lines); hunks: -10,7 +10,9; -49,6 +51,7 @@ server_configs:
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml
@@ -10,7 +10,9 @@
-#                             anything but auto/bfloat16.
+#                             anything but auto/bfloat16. Written out as `auto`
+#                             (the default) only because the perf harness
+#                             records a missing dtype as fp8.
@@ -49,6 +51,7 @@ server_configs:
+      dtype: auto
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +6/-1
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21053 - [None][fix] Responses: a reasoning object turns thinking on; DeepSeek-V4.1 takes OpenAI effort levels

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21053
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`；关联提交 `0c259e600387`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+77/-4，可读 patch 119 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-1 (15 lines); hunks: -89,6 +89,16; -612,8 +622,11 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template，涉及 `apply_chat_template`；`tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +15/-0 (15 lines); hunks: -311,6 +311,21 @@ def test_apply_chat_template_passes_through_reasoning_effor...; symbols: test_apply_chat_template_passes_through_reasoning_effort, test_apply_chat_template_places_openai_effort_levels_on_the_budget, test_apply_chat_template_tokenizes_the_rendered_prompt，涉及 `test_apply_chat_template_passes_through_reasoning_effort, test_apply_chat_template_places_openai_effort_levels_on_the_budget, test_apply_chat_template_tokenizes_the_rendered_prompt`。
- 代码 diff 细节:
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-1 (15 lines); hunks: -89,6 +89,16; -612,8 +622,11 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +15/-0 (15 lines); hunks: -311,6 +311,21 @@ def test_apply_chat_template_passes_through_reasoning_effor...; symbols: test_apply_chat_template_passes_through_reasoning_effort, test_apply_chat_template_places_openai_effort_levels_on_the_budget, test_apply_chat_template_tokenizes_the_rendered_prompt
- 关键代码摘录:

```diff
diff -- tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py
@@ -89,6 +89,16 @@
+# OpenAI's reasoning levels, placed on the same budget: the levels the checkpoint
+# names keep their budgets, and the others fall between them in order.
+OPENAI_REASONING_EFFORTS = {
+    "minimal": 25,
+    "low": 50,
+    "medium": 62,
diff -- tests/unittest/llmapi/test_deepseek_v41_tokenizer.py
@@ -311,6 +311,21 @@ def test_apply_chat_template_passes_through_reasoning_effort(effort, budget):
+@pytest.mark.parametrize(
+    "effort, budget",
+    [("minimal", 25), ("low", 50), ("medium", 62), ("high", 75), ("xhigh", 87), ("max", 100)],
+)
+def test_apply_chat_template_places_openai_effort_levels_on_the_budget(effort, budget):
+    """OpenAI's level names reach the renderer as budgets; the renderer itself stays strict."""
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-1
  - tests: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +15/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21104 - [None][fix] DeepSeek-V4.1: namespaced Responses tools and calls in the checkpoint's form

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21104
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/extensions/deepseek_v41.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`；关联提交 `a8ec29c58e19`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+745/-28，可读 patch 900 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +119/-0 (119 lines); hunks: -226,6 +226,104 @@ def test_tool_names_are_namespace_qualified():; -426,6 +524,21 @@ def _load_vendor_encoding():; symbols: test_tool_names_are_namespace_qualified, _assistant_call, test_tool_call_names_are_namespace_qualified, test_a_call_name_the_encoder_rejects_is_rendered_as_written，涉及 `test_tool_names_are_namespace_qualified, _assistant_call, test_tool_call_names_are_namespace_qualified`；`tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +87/-8 (95 lines); hunks: -40,8 +40,9; -207,12 +208,89 @@ def _tools_from_openai_format(tools: list[dict[str, Any]])...; symbols: _tools_from_openai_format, _tool_calls_from_openai_format, _tool_call_name_for_encoding, _qualified_names_by_dotted_spelling，涉及 `_tools_from_openai_format, _tool_calls_from_openai_format, _tool_call_name_for_encoding`；`tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` added +323/-0 (323 lines); hunks: -0,0 +1,323; symbols: _object, _responses_tools, _checkpoint_tools, _request，涉及 `_object, _responses_tools, _checkpoint_tools`；`tensorrt_llm/serve/extensions/deepseek_v41.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: DeepseekV41ServingExtension, serialize_tool，涉及 `DeepseekV41ServingExtension, serialize_tool`。
- 代码 diff 细节:
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +119/-0 (119 lines); hunks: -226,6 +226,104 @@ def test_tool_names_are_namespace_qualified():; -426,6 +524,21 @@ def _load_vendor_encoding():; symbols: test_tool_names_are_namespace_qualified, _assistant_call, test_tool_call_names_are_namespace_qualified, test_a_call_name_the_encoder_rejects_is_rendered_as_written
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +87/-8 (95 lines); hunks: -40,8 +40,9; -207,12 +208,89 @@ def _tools_from_openai_format(tools: list[dict[str, Any]])...; symbols: _tools_from_openai_format, _tool_calls_from_openai_format, _tool_call_name_for_encoding, _qualified_names_by_dotted_spelling
  - `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` added +323/-0 (323 lines); hunks: -0,0 +1,323; symbols: _object, _responses_tools, _checkpoint_tools, _request
  - `tensorrt_llm/serve/extensions/deepseek_v41.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: DeepseekV41ServingExtension, serialize_tool
- 关键代码摘录:

```diff
diff -- tests/unittest/llmapi/test_deepseek_v41_tokenizer.py
@@ -226,6 +226,104 @@ def test_tool_names_are_namespace_qualified():
+def _assistant_call(name, **namespace_fields):
+    """An assistant turn with one call; ``namespace_fields`` go on the call."""
+    call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
+    for location, namespace in namespace_fields.items():
+        target = call if location == "call" else call["function"]
+        target["namespace"] = namespace
diff -- tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py
@@ -40,8 +40,9 @@
-5. **Tool names are namespace-qualified** (``namespace::name``), and a namespace
-   description is prepended to the tool description.
+5. **Tool names are namespace-qualified** (``namespace::name``), in the tool
+   schemas and in the tool calls, and a namespace description is prepended to
+   the tool description.
@@ -207,12 +208,89 @@ def _tools_from_openai_format(tools: list[dict[str, Any]]) -> list[dict[str, Any
diff -- tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py
@@ -0,0 +1,323 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +119/-0; `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` added +323/-0
  - runtime: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +87/-8; `tensorrt_llm/serve/extensions/deepseek_v41.py` added +57/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20769 - [None][fix] Run DeepSeek-V4.1-Flash on SM120

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20769
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `c94fc1c5ada2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+140/-31，可读 patch 411 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +2/-0 (2 lines); hunks: -2317,6 +2317,8 @@ def test_empty_decoder_layer_participates_only_in_required...; symbols: test_empty_decoder_layer_participates_only_in_required_collectives, test_empty_decoder_moe_runs_expert_communication_without_local_gemms，涉及 `test_empty_decoder_layer_participates_only_in_required_collectives, test_empty_decoder_moe_runs_expert_communication_without_local_gemms`；`tensorrt_llm/_torch/modules/linear.py` modified +35/-7 (42 lines); hunks: -3462,15 +3462,42 @@ def apply(self, module: Linear, input: torch.Tensor,; -3532,8 +3559,9 @@ class MXFP8LinearMethod(LinearMethodBase):; symbols: apply, _mxfp8_cutlass_op_available, _mxfp8_flashinfer_only, mxfp8_gemm_backend_override，涉及 `apply, _mxfp8_cutlass_op_available, _mxfp8_flashinfer_only`；`tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +19/-5 (24 lines); hunks: -13,7 +13,11; -108,15 +112,21 @@ def __init__(; symbols: __init__, _project_output, forward，涉及 `__init__, _project_output, forward`；`tensorrt_llm/_torch/attention/backends/sparse/csa2/weights.py` modified +17/-0 (17 lines); hunks: -5,6 +5,9; -188,5 +191,19 @@ def load_attention_weights(; symbols: load_attention_weights，涉及 `load_attention_weights`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +2/-0 (2 lines); hunks: -2317,6 +2317,8 @@ def test_empty_decoder_layer_participates_only_in_required...; symbols: test_empty_decoder_layer_participates_only_in_required_collectives, test_empty_decoder_moe_runs_expert_communication_without_local_gemms
  - `tensorrt_llm/_torch/modules/linear.py` modified +35/-7 (42 lines); hunks: -3462,15 +3462,42 @@ def apply(self, module: Linear, input: torch.Tensor,; -3532,8 +3559,9 @@ class MXFP8LinearMethod(LinearMethodBase):; symbols: apply, _mxfp8_cutlass_op_available, _mxfp8_flashinfer_only, mxfp8_gemm_backend_override
  - `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +19/-5 (24 lines); hunks: -13,7 +13,11; -108,15 +112,21 @@ def __init__(; symbols: __init__, _project_output, forward
  - `tensorrt_llm/_torch/attention/backends/sparse/csa2/weights.py` modified +17/-0 (17 lines); hunks: -5,6 +5,9; -188,5 +191,19 @@ def load_attention_weights(; symbols: load_attention_weights
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` modified +7/-3 (10 lines); hunks: -961,7 +961,11 @@ def _run_autotuner_warmup(; -985,15 +989,15 @@ def _run_autotuner_warmup(; symbols: _run_autotuner_warmup
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -2317,6 +2317,8 @@ def test_empty_decoder_layer_participates_only_in_required_collectives(
+# SM120 pads attention-DP inputs to the largest rank; this checks the unpadded path.
+@skip_blackwell_geforce
diff -- tensorrt_llm/_torch/modules/linear.py
@@ -3462,15 +3462,42 @@ def apply(self, module: Linear, input: torch.Tensor,
-    """Cached check for whether the CUTLASS MXFP8xMXFP8 GEMM op is compiled in.
+    """Check whether the CUTLASS MXFP8xMXFP8 GEMM op is compiled in and runs on this GPU.
-    return hasattr(torch.ops.trtllm,
-                   "mxfp8_mxfp8_gemm") and torch.cuda.is_available(
-                   ) and torch.cuda.get_device_capability()[0] >= 10
+    return hasattr(
diff -- tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py
@@ -13,7 +13,11 @@
-from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
+from tensorrt_llm._torch.modules.linear import (
+    Linear,
+    TensorParallelMode,
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +2/-0
  - runtime: `tensorrt_llm/_torch/modules/linear.py` modified +35/-7; `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +19/-5; `tensorrt_llm/_torch/attention/backends/sparse/csa2/weights.py` modified +17/-0; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` modified +7/-3; `cpp/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/sm120_blockwise_gemm/sm120_fp8_gemm_1d1d.cuh` modified +7/-1; `tensorrt_llm/_torch/attention/backends/sparse/csa2/backend.py` modified +4/-4
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21063 - [None][test] Add coverage for DeepseekV41ForConditionalGeneration

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21063
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py`；关联提交 `19c1f46acc73`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+168/-0，可读 patch 176 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: test_conditional_generation_image_forward，涉及 `test_conditional_generation_image_forward`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: test_conditional_generation_image_forward
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py
@@ -0,0 +1,167 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` added +167/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21319 - [https://nvbugs/6993575][fix] Remove the DeepSeek-V4 metadata recompile and nondeterministic mHC split-K

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21319
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`；关联提交 `3dbc06fbc978`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+1149/-247，可读 patch 2039 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +109/-0 (109 lines); hunks: -394,6 +394,7 @@ def _active_compressed_position_ids(; -514,6 +515,114 @@ def run(new_comp_by_ratio):; symbols: _active_compressed_position_ids, run, _reference_gen_position_ids, test_gen_compressed_position_ids_static_shapes_no_recompile，涉及 `_active_compressed_position_ids, run, _reference_gen_position_ids`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` modified +59/-37 (96 lines); hunks: -203,6 +203,16 @@ def __post_init__(self):; -954,22 +964,16 @@ def prepare_compressed_kv_metadata(; symbols: __post_init__, prepare_compressed_kv_metadata, on_update_kv_lens, _compute_token_positions，涉及 `__post_init__, prepare_compressed_kv_metadata, on_update_kv_lens`；`tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/metadata.py` modified +25/-21 (46 lines); hunks: -165,20 +165,21 @@ def _ragged_verification_enabled(self) -> bool:; -192,6 +193,7 @@ def _warmup_dspark_ragged_compressor_metadata(self) -> None:; symbols: _ragged_verification_enabled, _warmup_dspark_ragged_compressor_metadata，涉及 `_ragged_verification_enabled, _warmup_dspark_ragged_compressor_metadata`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +109/-0 (109 lines); hunks: -394,6 +394,7 @@ def _active_compressed_position_ids(; -514,6 +515,114 @@ def run(new_comp_by_ratio):; symbols: _active_compressed_position_ids, run, _reference_gen_position_ids, test_gen_compressed_position_ids_static_shapes_no_recompile
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` modified +59/-37 (96 lines); hunks: -203,6 +203,16 @@ def __post_init__(self):; -954,22 +964,16 @@ def prepare_compressed_kv_metadata(; symbols: __post_init__, prepare_compressed_kv_metadata, on_update_kv_lens, _compute_token_positions
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/metadata.py` modified +25/-21 (46 lines); hunks: -165,20 +165,21 @@ def _ragged_verification_enabled(self) -> bool:; -192,6 +193,7 @@ def _warmup_dspark_ragged_compressor_metadata(self) -> None:; symbols: _ragged_verification_enabled, _warmup_dspark_ragged_compressor_metadata
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py
@@ -394,6 +394,7 @@ def _active_compressed_position_ids(
+    metadata.gen_position_params_cuda = torch.empty(3, dtype=torch.int32, device=DEVICE)
@@ -514,6 +515,114 @@ def run(new_comp_by_ratio):
+def _reference_gen_position_ids(
+    cu: list[int],
+    past: list[int],
+    num_contexts: int,
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py
@@ -203,6 +203,16 @@ def __post_init__(self):
+        # Device scalars (num_contexts, num_generations, num_gen_tokens_per_seq)
+        # for the shape-static generation position-id graph.
+        self.gen_position_params_cuda = self.get_empty(
+            self.cuda_graph_buffers,
+            (3,),
+            dtype=torch.int,
diff -- tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/metadata.py
@@ -165,20 +165,21 @@ def _ragged_verification_enabled(self) -> bool:
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py` modified +109/-0
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` modified +59/-37; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/metadata.py` modified +25/-21
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_compressor_module.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21350 - [TRTLLM-16288][feat] Integrate sparse KV offload for DeepSeek-V4 Flash and GLM5.2 on KVCM2

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21350
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/compressor.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/metadata.py` 等 14 个文件；关联提交 `15e973a7cffa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 107 个文件，+13135/-3622，可读 patch 21095 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +1674/-141 (1815 lines); hunks: -21,6 +21,7; -30,6 +31,7; symbols: _SparseRuntime, __init__, sparse_index_table_specs, configure_buffers，涉及 `_SparseRuntime, __init__, sparse_index_table_specs`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py` modified +585/-699 (1284 lines); hunks: -13,48 +13,42; -124,124 +118,218 @@ def test_sparse_offload_stage_without_local_csa_allocate...; symbols: _metadata, test_sparse_offload_stage_without_local_csa_allocates_nothing, test_sparse_metadata_uses_native_capacity_and_configured_width, test_nvfp4_scratch_keeps_a_zeroed_tail_past_its_rows，涉及 `_metadata, test_sparse_offload_stage_without_local_csa_allocates_nothing, test_sparse_metadata_uses_native_capacity_and_configured_width`；`tests/unittest/_torch/attention/sparse/dsa/test_dsa_offload_cache_manager.py` added +1083/-0 (1083 lines); hunks: -0,0 +1,1083; symbols: _pretrained_config, _pretrained_config_all_full, _manager, _request，涉及 `_pretrained_config, _pretrained_config_all_full, _manager`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +325/-395 (720 lines); hunks: -15,22 +15,23; -44,30 +45,24; symbols: _estimate_non_sliding_attn_size_per_token, _estimate_swa_cache_size, _get_attn_bytes_per_token，涉及 `_estimate_non_sliding_attn_size_per_token, _estimate_swa_cache_size, _get_attn_bytes_per_token`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +1674/-141 (1815 lines); hunks: -21,6 +21,7; -30,6 +31,7; symbols: _SparseRuntime, __init__, sparse_index_table_specs, configure_buffers
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py` modified +585/-699 (1284 lines); hunks: -13,48 +13,42; -124,124 +118,218 @@ def test_sparse_offload_stage_without_local_csa_allocate...; symbols: _metadata, test_sparse_offload_stage_without_local_csa_allocates_nothing, test_sparse_metadata_uses_native_capacity_and_configured_width, test_nvfp4_scratch_keeps_a_zeroed_tail_past_its_rows
  - `tests/unittest/_torch/attention/sparse/dsa/test_dsa_offload_cache_manager.py` added +1083/-0 (1083 lines); hunks: -0,0 +1,1083; symbols: _pretrained_config, _pretrained_config_all_full, _manager, _request
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +325/-395 (720 lines); hunks: -15,22 +15,23; -44,30 +45,24; symbols: _estimate_non_sliding_attn_size_per_token, _estimate_swa_cache_size, _get_attn_bytes_per_token
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py` modified +175/-466 (641 lines); hunks: -9,12 +9,19; -58,6 +65,23 @@ def _deepseek_v4_local_to_global_kernel(; symbols: _deepseek_v4_local_to_global_kernel, deepseek_v4_local_to_global_indices
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py
@@ -21,6 +21,7 @@
+from tensorrt_llm._torch.attention.backends.sparse import offload as sparse_offload
@@ -30,6 +31,7 @@
+from tensorrt_llm._torch.attention.backends.sparse.offload import SparseOffloadPaddingRegion
@@ -41,10 +43,17 @@
+from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv_cache_v2_module
+    CUDA_GRAPH_DUMMY_REQUEST_ID,
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py
@@ -13,48 +13,42 @@
-"""Sparse offload metadata, attention integration, and CUDA graph replay tests."""
+"""Native Batch fetch adaptation and persistent DeepSeek-V4 offload metadata."""
-import math
-from dataclasses import replace
-import triton
-import triton.language as tl
diff -- tests/unittest/_torch/attention/sparse/dsa/test_dsa_offload_cache_manager.py
@@ -0,0 +1,1083 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +1674/-141; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py` modified +585/-699; `tests/unittest/_torch/attention/sparse/dsa/test_dsa_offload_cache_manager.py` added +1083/-0; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_kernels.py` modified +260/-315
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/cache_manager.py` modified +325/-395; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/kernels.py` modified +175/-466; `tensorrt_llm/_torch/attention/backends/sparse/offload_kernels.py` added +454/-0; `tensorrt_llm/_torch/attention/backends/sparse/dsa/cache_manager.py` modified +347/-38
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_offload.py`, `tests/unittest/_torch/attention/sparse/dsa/test_dsa_offload_cache_manager.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_kernels.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21892 - [None][feat] Fused DSA prefill indexer + exact top-k (throwaway top-k) on SM100/SM103

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21892
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk/prefill/policy_dsv4.py`；关联提交 `5626ccfa7d7e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 82 个文件，+41992/-2，可读 patch 42157 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk/prefill/policy_dsv4.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: runtime_samples, block_samples, individual_sample_key, model_proposal_rank，涉及 `runtime_samples, block_samples, individual_sample_key`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk/prefill/policy_dsv4.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: runtime_samples, block_samples, individual_sample_key, model_proposal_rank
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk/prefill/policy_dsv4.py
@@ -0,0 +1,71 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk/prefill/policy_dsv4.py` added +71/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk/prefill/policy_dsv4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21438 - [TRTLLM-16622][feat] DeepSeek-V4.1: Perf optimizations for DS-V4.1-Flash-NVFP4

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21438
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/deepseekV4BlockTable.cu`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py`, `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseek_v41_processor.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` 等 24 个文件；关联提交 `bb8356191651`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 419 个文件，+61116/-5851，可读 patch 73313 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1298/-106 (1404 lines); hunks: -15,14 +15,18; -44,20 +48,37; symbols: __init__, forward, attend_live_rows, _forward_live_rows，涉及 `__init__, forward, attend_live_rows`；`tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +559/-50 (609 lines); hunks: -31,7 +31,8; -49,13 +50,17; symbols: forward, DeepseekV4Linear, fetch_e_score_correction_bias，涉及 `forward, DeepseekV4Linear, fetch_e_score_correction_bias`；`tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` added +427/-0 (427 lines); hunks: -0,0 +1,427; symbols: PassRows, clear, live_counts, decoder_pass_buckets，涉及 `PassRows, clear, live_counts`；`tensorrt_llm/_torch/models/deepseek_v41_processor.py` modified +121/-2 (123 lines); hunks: -14,8 +14,10; -29,15 +31,101; symbols: _TurnPrefixTokenCache, __init__, supports, encode，涉及 `_TurnPrefixTokenCache, __init__, supports`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1298/-106 (1404 lines); hunks: -15,14 +15,18; -44,20 +48,37; symbols: __init__, forward, attend_live_rows, _forward_live_rows
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +559/-50 (609 lines); hunks: -31,7 +31,8; -49,13 +50,17; symbols: forward, DeepseekV4Linear, fetch_e_score_correction_bias
  - `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` added +427/-0 (427 lines); hunks: -0,0 +1,427; symbols: PassRows, clear, live_counts, decoder_pass_buckets
  - `tensorrt_llm/_torch/models/deepseek_v41_processor.py` modified +121/-2 (123 lines); hunks: -14,8 +14,10; -29,15 +31,101; symbols: _TurnPrefixTokenCache, __init__, supports, encode
  - `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +107/-0 (107 lines); hunks: -2,6 +2,8; -25,6 +27,7; symbols: test_wrapper_request_lifecycle_preserves_image_history, _shared_cache_frontend, test_prompt_token_cache_shared_by_processes
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -15,14 +15,18 @@
+import json
+from collections.abc import Callable
+from pathlib import Path
+from tensorrt_llm._utils import mpi_disabled
@@ -44,20 +48,37 @@
+    bounded_replay_tokens,
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -31,7 +31,8 @@
-from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional
+from collections.abc import Callable
+from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Union
@@ -49,13 +50,17 @@
+from tensorrt_llm.logger import logger
+from ..custom_ops import router_logit_partials as router_partials
diff -- tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py
@@ -0,0 +1,427 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1298/-106; `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +559/-50; `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` added +427/-0; `tensorrt_llm/_torch/models/deepseek_v41_processor.py` modified +121/-2; `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +54/-10; `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +4/-0
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +107/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22414 - [TRTLLM-16622][feat] DeepSeek-V4.1: MXFP4 Engram tables

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22414
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `befcc89dcf1f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+296/-78，可读 patch 866 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +43/-0 (43 lines); hunks: -63,6 +63,7; -374,6 +375,17 @@ def logical_shape(self, stored_shape: Sequence[int]) -> Tup...; symbols: logical_shape, parse_quantization_layout, engram_table_is_mxfp4，涉及 `logical_shape, parse_quantization_layout, engram_table_is_mxfp4`；`tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +18/-7 (25 lines); hunks: -52,6 +52,7; -434,7 +435,8 @@ def _engram_table_share_key(checkpoint_dir: Optional[str], l...; symbols: _engram_table_share_key, DeepseekV41Engram, __init__, _load_from_state_dict，涉及 `_engram_table_share_key, DeepseekV41Engram, __init__`；`tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +56/-26 (82 lines); hunks: -52,17 +52,35 @@ def _buckets(num_heads: int) -> list[int]:; -100,7 +118,7 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _buckets, _checkpoint, _table_values, _config，涉及 `_buckets, _checkpoint, _table_values`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +43/-0 (43 lines); hunks: -63,6 +63,7; -374,6 +375,17 @@ def logical_shape(self, stored_shape: Sequence[int]) -> Tup...; symbols: logical_shape, parse_quantization_layout, engram_table_is_mxfp4
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +18/-7 (25 lines); hunks: -52,6 +52,7; -434,7 +435,8 @@ def _engram_table_share_key(checkpoint_dir: Optional[str], l...; symbols: _engram_table_share_key, DeepseekV41Engram, __init__, _load_from_state_dict
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +56/-26 (82 lines); hunks: -52,17 +52,35 @@ def _buckets(num_heads: int) -> list[int]:; -100,7 +118,7 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _buckets, _checkpoint, _table_values, _config
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/configs/deepseek_v41.py
@@ -63,6 +63,7 @@
+    "engram_table_is_mxfp4",
@@ -374,6 +375,17 @@ def logical_shape(self, stored_shape: Sequence[int]) -> Tuple[int, ...]:
+# Engram tables of a checkpoint with ``quantization_config.engram_embed_quant == "mxfp4"``: e2m1
+# pairs in uint8, element ``2k`` in byte ``k``'s low nibble, one e8m0 scale per 32 columns.
+_ENGRAM_EMBED_MXFP4 = DeepseekV41QuantLayout(
+    weight_dtype="mxfp4_e2m1",
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -52,6 +52,7 @@
+    engram_table_is_mxfp4,
@@ -434,7 +435,8 @@ def _engram_table_share_key(checkpoint_dir: Optional[str], layer_id: int) -> Opt
-    """Pinned-CPU FP8 lookup, keys-first WKV and FP32 gating, without convolution.
+    """Pinned-CPU FP8 or MXFP4 (``table_mxfp4``) lookup, keys-first WKV and FP32 gating, without
+    convolution.
@@ -452,6 +454,7 @@ def __init__(
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -52,17 +52,35 @@ def _buckets(num_heads: int) -> list[int]:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +43/-0; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +18/-7
  - tests: `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +56/-26
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22360 - [TRTLLM-16622][perf] DeepSeek-V4.1: mHC split boundaries and coefficient kernels for decode batches

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22360
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `079a3fb6bc3c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+3167/-107，可读 patch 3729 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +63/-21 (84 lines); hunks: -60,9 +60,12; -1010,17 +1013,38 @@ def apply(states: torch.Tensor) -> None:; symbols: apply, _mhc_split, _mhc_fused_allreduce, forward，涉及 `apply, _mhc_split, _mhc_fused_allreduce`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +63/-21 (84 lines); hunks: -60,9 +60,12; -1010,17 +1013,38 @@ def apply(states: torch.Tensor) -> None:; symbols: apply, _mhc_split, _mhc_fused_allreduce, forward
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -60,9 +60,12 @@
+    LOWM_MAX_TOKENS,
+    MMA_SYNC_MAX_TOKENS,
+    mhc_post_collapse_norm,
@@ -1010,17 +1013,38 @@ def apply(states: torch.Tensor) -> None:
-    def _mhc_split(self, num_tokens: int) -> bool:
-        """Split this layer's boundaries: decode-sized rows under CUDA-graph multi-stream.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +63/-21
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22359 - [TRTLLM-16622][perf] DeepSeek-V4.1: small-M FP8/MXFP8 GEMM with BF16 weight conversion, swapped operands, packed index queries and SwiGLU output

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22359
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`；关联提交 `f95465183795`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+842/-85，可读 patch 1190 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +10/-2 (12 lines); hunks: -48,7 +48,7; -1708,10 +1708,18 @@ def full_tp_shared_expert_forward(; symbols: full_tp_shared_expert_forward，涉及 `full_tp_shared_expert_forward`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +10/-2 (12 lines); hunks: -48,7 +48,7; -1708,10 +1708,18 @@ def full_tp_shared_expert_forward(; symbols: full_tp_shared_expert_forward
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -48,7 +48,7 @@
-from tensorrt_llm._utils import get_sm_version, is_sm_100f, is_sm_120f
+from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, is_sm_100f, is_sm_120f
@@ -1708,10 +1708,18 @@ def full_tp_shared_expert_forward(
-    from ..modules.low_m_gemm import mxfp8_lowm_linear
+    from ..modules.low_m_gemm import mxfp8_lowm_linear, swiglu_out_supported
+    if is_blackwell_datacenter() and swiglu_out_supported(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +10/-2
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22364 - [TRTLLM-16622][perf] DeepSeek-V4.1: Engram decode hashes and history scatter in one launch, pair gathers and a prologue fork

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22364
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `6e0b82f87d69`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+861/-110，可读 patch 1478 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +244/-29 (273 lines); hunks: -26,7 +26,7; -70,7 +70,7; symbols: __init__, _EngramKvPair, launch_on, take，涉及 `__init__, _EngramKvPair, launch_on`；`tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +20/-9 (29 lines); hunks: -3155,8 +3155,12 @@ def forward(; -3229,6 +3233,9 @@ def launch_engram_precomputes(start_layer: int) -> None:; symbols: forward, launch_engram_precomputes，涉及 `forward, launch_engram_precomputes`；`tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +4/-0 (4 lines); hunks: -87,11 +87,15 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _hash_provider，涉及 `_hash_provider`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +244/-29 (273 lines); hunks: -26,7 +26,7; -70,7 +70,7; symbols: __init__, _EngramKvPair, launch_on, take
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +20/-9 (29 lines); hunks: -3155,8 +3155,12 @@ def forward(; -3229,6 +3233,9 @@ def launch_engram_precomputes(start_layer: int) -> None:; symbols: forward, launch_engram_precomputes
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +4/-0 (4 lines); hunks: -87,11 +87,15 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _hash_provider
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -26,7 +26,7 @@
-from tensorrt_llm._utils import mpi_disabled
+from tensorrt_llm._utils import is_blackwell_datacenter, mpi_disabled
@@ -70,7 +70,7 @@
-from ..utils import AuxStreamType, MxFp8QuantizedTensor
+from ..utils import AuxStreamType, MxFp8QuantizedTensor, decode_stream_priority
@@ -94,6 +94,7 @@
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -3155,8 +3155,12 @@ def forward(
+        prologue = None
-            inputs_embeds = self.embed_tokens(input_ids)
+            prologue = self._fork_prologue(input_ids)
+            inputs_embeds = (
+                prologue.inputs_embeds if prologue is not None else self.embed_tokens(input_ids)
+            )
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -87,11 +87,15 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +244/-29; `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +20/-9
  - tests: `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22358 - [TRTLLM-16622][perf] DeepSeek-V4.1: SM107 MXFP8 prefill GEMM, CSA2 projections and self-sampling GVR decode

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22358
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`；关联提交 `d1819e9b2597`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+588/-114，可读 patch 1155 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +3/-1 (4 lines); hunks: -3627,10 +3627,12 @@ def __init__(self, model_config: ModelConfig[PretrainedC...; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +3/-1 (4 lines); hunks: -3627,10 +3627,12 @@ def __init__(self, model_config: ModelConfig[PretrainedC...; symbols: __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -3627,10 +3627,12 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig]):
-        # FP8 block-scale projections race the small-M kernel against the quantized GEMM.
+        # FP8 block-scale projections race the small-M kernel against the quantized GEMM; on SM107
+        # prefill-sized MXFP8 projections run on the CuTe DSL GEMM.
+                module.use_sm107_mxfp8_prefill_gemm = True
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22355 - [TRTLLM-16622][perf] DeepSeek-V4.1: cheaper executor, scheduler and sampler host work per step

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22355
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `886ac90c524c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 40 个文件，+890/-223，可读 patch 2144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-5 (11 lines); hunks: -3890,11 +3890,12 @@ def prepare_request_inputs(; symbols: prepare_request_inputs，涉及 `prepare_request_inputs`；`tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +2/-0 (2 lines); hunks: -3538,6 +3538,8 @@ def _finalize_hc_state(self, hc_state) -> torch.Tensor:; symbols: _finalize_hc_state，涉及 `_finalize_hc_state`；`tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2180,6 +2180,7 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; symbols: test_adp_replay_counts_follow_final_execution，涉及 `test_adp_replay_counts_follow_final_execution`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-5 (11 lines); hunks: -3890,11 +3890,12 @@ def prepare_request_inputs(; symbols: prepare_request_inputs
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +2/-0 (2 lines); hunks: -3538,6 +3538,8 @@ def _finalize_hc_state(self, hc_state) -> torch.Tensor:; symbols: _finalize_hc_state
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2180,6 +2180,7 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; symbols: test_adp_replay_counts_follow_final_execution
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -3890,11 +3890,12 @@ def prepare_request_inputs(
-        contexts.extend(
-            request
-            for request in scheduled_requests.generation_requests
-            if not request.is_dummy and request.py_request_id in promoted_context_request_ids
-        )
+        if promoted_context_request_ids:
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -3538,6 +3538,8 @@ def _finalize_hc_state(self, hc_state) -> torch.Tensor:
+    skip_adp_count_gather=True,
+    skip_verify_row_gather=True,
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -2180,6 +2180,7 @@ def test_adp_replay_counts_follow_final_execution(monkeypatch, mode, speculative
+            cuda_graph_runner=None,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-5; `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +2/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22363 - [TRTLLM-16622][perf] DeepSeek-V4.1: MoE decode at attention TP with FC1-only TRTLLM-Gen runs, a CuTe DSL FC2, one-cluster routing and dynamic EP

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22363
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` 等 6 个文件；关联提交 `97e061417cce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+1944/-220，可读 patch 3100 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +16/-1 (17 lines); hunks: -18,7 +18,7; -70,6 +70,7; symbols: _AttentionDPEngramEmbeddings, DeepseekV41Model, __init__，涉及 `_AttentionDPEngramEmbeddings, DeepseekV41Model, __init__`；`tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +9/-1 (10 lines); hunks: -1544,11 +1544,14 @@ def __init__(; -1615,7 +1618,9 @@ def forward(; symbols: __init__, forward，涉及 `__init__, forward`；`tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py` added +604/-0 (604 lines); hunks: -0,0 +1,604; symbols: _Kernel, __init__, check, launch，涉及 `_Kernel, __init__, check`；`tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +154/-7 (161 lines); hunks: -16,6 +16,8; -197,9 +199,11 @@ class DSv4RouteNvfp4QuantKernel:; symbols: DSv4RouteNvfp4QuantKernel, __init__, kernel，涉及 `DSv4RouteNvfp4QuantKernel, __init__, kernel`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +16/-1 (17 lines); hunks: -18,7 +18,7; -70,6 +70,7; symbols: _AttentionDPEngramEmbeddings, DeepseekV41Model, __init__
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +9/-1 (10 lines); hunks: -1544,11 +1544,14 @@ def __init__(; -1615,7 +1618,9 @@ def forward(; symbols: __init__, forward
  - `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py` added +604/-0 (604 lines); hunks: -0,0 +1,604; symbols: _Kernel, __init__, check, launch
  - `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +154/-7 (161 lines); hunks: -16,6 +16,8; -197,9 +199,11 @@ class DSv4RouteNvfp4QuantKernel:; symbols: DSv4RouteNvfp4QuantKernel, __init__, kernel
  - `tests/unittest/_torch/moe/test_dsv4_route_quant.py` modified +92/-0 (92 lines); hunks: -208,3 +208,95 @@ def run(tactic, routing_tables):; symbols: run, _assert_same_tables, test_one_cluster_route_matches_the_cute_kernel
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -18,7 +18,7 @@
-from dataclasses import dataclass, field
+from dataclasses import dataclass, field, replace
@@ -70,6 +70,7 @@
+from ..moe.fused_moe.impl_contract import MOE_DECODE_OPTIONS, MoEDecodeOptions
@@ -334,6 +335,9 @@ class _AttentionDPEngramEmbeddings:
+# MoE calls of up to this many rows (decode sizes, where the 8-row FC2 cubin tiles run in rounds) take the CuTe DSL
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -1544,11 +1544,14 @@ def __init__(
+        small_m_logit_partials: bool = False,
+        # The model opted into partials from ``router_logit_partials.SMALL_M_MIN_ROWS`` rows.
+        self.small_m_logit_partials = small_m_logit_partials
@@ -1615,7 +1618,9 @@ def forward(
-        if partials and router_partials.applies(hidden_states, self.weight):
+        if partials and router_partials.applies(
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py
@@ -0,0 +1,604 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +16/-1; `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +9/-1; `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py` added +604/-0; `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +154/-7
  - tests: `tests/unittest/_torch/moe/test_dsv4_route_quant.py` modified +92/-0; `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/moe/test_dsv4_route_quant.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22352 - [TRTLLM-16622][feat] DeepSeek-V4.1: restore earlier encoder checkpoints without shortening prefix reuse (KVCacheManagerV2 OPTIONAL endpoints)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22352
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `8727fd0b19e2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+1537/-338，可读 patch 3294 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +172/-16 (188 lines); hunks: -60,9 +60,10 @@ def _prepare_chunk(manager, request, offset, length):; -77,10 +78,11 @@ def reference(model, metadata, ids, prefix=256, chunks=None,...; symbols: _prepare_chunk, reference，涉及 `_prepare_chunk, reference`；`tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +52/-30 (82 lines); hunks: -109,21 +109,22 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; -132,11 +133,16 @@ def test_partial_global_hit_copies_tail_and_replays_encode...; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery, test_partial_global_hit_copies_tail_and_replays_encoder, test_dummy_context_uses_base_lifecycle_without_publishing，涉及 `test_snapshot_policy_follows_reuse_and_encoder_recovery, test_partial_global_hit_copies_tail_and_replays_encoder, test_dummy_context_uses_base_lifecycle_without_publishing`；`tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +13/-6 (19 lines); hunks: -520,7 +520,9 @@ def check(indices, rows, counts, label):; -854,7 +856,7 @@ def cache(local_mapping: Mapping) -> Iterator[tuple]:; symbols: check, _replay_attention, cache, check_floor，涉及 `check, _replay_attention, cache`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +8/-1 (9 lines); hunks: -653,7 +653,14 @@ def __init__(self, tokens_per_block: int, cuda_stream: int)...; symbols: __init__, resize，涉及 `__init__, resize`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +172/-16 (188 lines); hunks: -60,9 +60,10 @@ def _prepare_chunk(manager, request, offset, length):; -77,10 +78,11 @@ def reference(model, metadata, ids, prefix=256, chunks=None,...; symbols: _prepare_chunk, reference
  - `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +52/-30 (82 lines); hunks: -109,21 +109,22 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; -132,11 +133,16 @@ def test_partial_global_hit_copies_tail_and_replays_encode...; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery, test_partial_global_hit_copies_tail_and_replays_encoder, test_dummy_context_uses_base_lifecycle_without_publishing
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +13/-6 (19 lines); hunks: -520,7 +520,9 @@ def check(indices, rows, counts, label):; -854,7 +856,7 @@ def cache(local_mapping: Mapping) -> Iterator[tuple]:; symbols: check, _replay_attention, cache, check_floor
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +8/-1 (9 lines); hunks: -653,7 +653,14 @@ def __init__(self, tokens_per_block: int, cuda_stream: int)...; symbols: __init__, resize
  - `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +265/-134 (399 lines); hunks: -61,7 +61,7 @@ int64_t sumSlotBytes(StorageManager const& storage, CacheLevel...; -130,7 +130,9 @@ KvCache::KvCache(KvCacheManager& manager, ReuseScope reuseSc...
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py
@@ -60,9 +60,10 @@ def _prepare_chunk(manager, request, offset, length):
-def reference(model, metadata, ids, prefix=256, chunks=None, window=128, *, request):
-    """Explicit frozen Global encoder and final-window Decoder, without replay plans."""
-    start, end = max(0, prefix - window), ids.numel()
+def reference(model, metadata, ids, prefix=256, chunks=None, window=128, *, request, start, floor):
+    """Explicit layer loop from the request's recovery start and read floor: frozen Global
+    encoder and final-window Decoder."""
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py
@@ -109,21 +109,22 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(
-@pytest.mark.parametrize("prefix", [129, 255])
-def test_partial_global_hit_copies_tail_and_replays_encoder(cache_config, monkeypatch, prefix):
-    from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay
+@pytest.mark.parametrize("prefix,source_end", [(129, 384), (254, 384), (255, 384), (253, 255)])
+def test_partial_global_hit_copies_tail_and_replays_encoder(
+    cache_config, monkeypatch, prefix, source_end
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -520,7 +520,9 @@ def check(indices, rows, counts, label):
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +172/-16; `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +52/-30; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +13/-6; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py` modified +8/-1
  - runtime: `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +265/-134; `tensorrt_llm/_torch/attention/backends/sparse/csa2/cache_manager.py` modified +117/-19; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.cpp` modified +88/-8; `cpp/tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2.cpp` modified +37/-17
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_cache_manager.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22370 - [TRTLLM-16622][perf] DeepSeek-V4.1: steady decode-step prepare, row-bounded CSA2 page tables and cross-rank tactic merge

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22370
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `7a8a07721021`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 40 个文件，+3359/-505，可读 patch 5680 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-3 (25 lines); hunks: -57,7 +57,13; -73,6 +79,7; symbols: DeepseekV41ForCausalLM, runtime_hooks, __pp_init__, forward，涉及 `DeepseekV41ForCausalLM, runtime_hooks, __pp_init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-3 (25 lines); hunks: -57,7 +57,13; -73,6 +79,7; symbols: DeepseekV41ForCausalLM, runtime_hooks, __pp_init__, forward
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -57,7 +57,13 @@
-from ..modules.engram import Engram, ShardedFp8MultiHeadEmbedding, adp_exchange, engram_gate
+from ..modules.engram import (
+    Engram,
+    EngramPreReplayHook,
+    ShardedFp8MultiHeadEmbedding,
+    adp_exchange,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-3
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22694 - [None][perf] Enable qualified SM107 DeepSeek-V4.1 decode paths

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22694
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `837548d6ce55`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+2043/-437，可读 patch 3542 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +74/-21 (95 lines); hunks: -26,7 +26,7; -360,24 +360,45 @@ def __init__(self, shard: torch.Tensor) -> None:; symbols: __init__, _EngramKvPair, on_first_use，涉及 `__init__, _EngramKvPair, on_first_use`；`tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +16/-4 (20 lines); hunks: -1717,14 +1717,26 @@ def full_tp_shared_expert_forward(; symbols: full_tp_shared_expert_forward，涉及 `full_tp_shared_expert_forward`；`tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +93/-0 (93 lines); hunks: -56,6 +56,7; -68,6 +69,98; symbols: test_engram_projection_schedule_follows_topology, init_base, test_engram_consumer_pair_schedule_at_row_limit, test_engram_wkv_pair_joins_projection_once，涉及 `test_engram_projection_schedule_follows_topology, init_base, test_engram_consumer_pair_schedule_at_row_limit`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +74/-21 (95 lines); hunks: -26,7 +26,7; -360,24 +360,45 @@ def __init__(self, shard: torch.Tensor) -> None:; symbols: __init__, _EngramKvPair, on_first_use
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +16/-4 (20 lines); hunks: -1717,14 +1717,26 @@ def full_tp_shared_expert_forward(; symbols: full_tp_shared_expert_forward
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +93/-0 (93 lines); hunks: -56,6 +56,7; -68,6 +69,98; symbols: test_engram_projection_schedule_follows_topology, init_base, test_engram_consumer_pair_schedule_at_row_limit, test_engram_wkv_pair_joins_projection_once
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -26,7 +26,7 @@
-from tensorrt_llm._utils import is_blackwell_datacenter, mpi_disabled
+from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, mpi_disabled
@@ -360,24 +360,45 @@ def __init__(self, shard: torch.Tensor) -> None:
+# SM107 pairs the small TP8 WKV projections and gathers on the consuming stream.
+_SM107_ENGRAM_PAIR_MAX_ROWS = 8
-    """Two Engram layers' WKV shards ``[rows, out / tp]``, gathered in one launch on the Engram
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -1717,14 +1717,26 @@ def full_tp_shared_expert_forward(
-    if is_blackwell_datacenter() and swiglu_out_supported(
+    sm107_fusion = (
+        get_sm_version() == 107
+        and 0 < x.shape[0] <= 16
+        and w13.shape == (640, 5120)
+        and w2.shape == (5120, 320)
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -56,6 +56,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +74/-21; `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +16/-4
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +93/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22367 - [TRTLLM-16622][perf] DeepSeek-V4.1: mHC all-reduce boundaries

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22367
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `125850cb2e0b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+833/-128，可读 patch 1426 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +57/-6 (63 lines); hunks: -206,6 +206,35 @@ def forward(; -245,6 +274,8 @@ def _forward_live_rows(self, hidden_states, positions, attn_...; symbols: forward, _forward, _forward_live_rows, forward_live_rows，涉及 `forward, _forward, _forward_live_rows`；`tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +26/-15 (41 lines); hunks: -199,6 +199,8 @@ def __init__(; -1178,6 +1180,17 @@ def _lowm_o_a(self, rows: int) -> bool:; symbols: __init__, _lowm_o_a, _o_b, _reduce_o_b，涉及 `__init__, _lowm_o_a, _o_b`；`tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` modified +10/-8 (18 lines); hunks: -300,11 +300,12 @@ def _rubin_dsv4_o_lora_quantized_input(; -320,7 +321,7 @@ def _deepseek_v4_fp8_o_a_proj(; symbols: _rubin_dsv4_o_lora_quantized_input, _deepseek_v4_fp8_o_a_proj, _run_dsv4_o_lora_bmms, project_sparse_attn_output，涉及 `_rubin_dsv4_o_lora_quantized_input, _deepseek_v4_fp8_o_a_proj, _run_dsv4_o_lora_bmms`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +57/-6 (63 lines); hunks: -206,6 +206,35 @@ def forward(; -245,6 +274,8 @@ def _forward_live_rows(self, hidden_states, positions, attn_...; symbols: forward, _forward, _forward_live_rows, forward_live_rows
  - `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +26/-15 (41 lines); hunks: -199,6 +199,8 @@ def __init__(; -1178,6 +1180,17 @@ def _lowm_o_a(self, rows: int) -> bool:; symbols: __init__, _lowm_o_a, _o_b, _reduce_o_b
  - `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` modified +10/-8 (18 lines); hunks: -300,11 +300,12 @@ def _rubin_dsv4_o_lora_quantized_input(; -320,7 +321,7 @@ def _deepseek_v4_fp8_o_a_proj(; symbols: _rubin_dsv4_o_lora_quantized_input, _deepseek_v4_fp8_o_a_proj, _run_dsv4_o_lora_bmms, project_sparse_attn_output
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -206,6 +206,35 @@ def forward(
+        # O-B's TP reduction takes the caller's parameters, e.g. an early PDL trigger.
+        self.o_b_all_reduce_params = all_reduce_params
+        try:
+            return self._forward(
+                position_ids,
+                hidden_states,
diff -- tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py
@@ -199,6 +199,8 @@ def __init__(
+        # The caller's all-reduce parameters for O-B's TP reduction, set for one forward.
+        self.o_b_all_reduce_params = None
@@ -1178,6 +1180,17 @@ def _lowm_o_a(self, rows: int) -> bool:
+    def _o_b(self, x: torch.Tensor) -> torch.Tensor:
+        """O-B with its TP reduction under the caller's all-reduce parameters."""
+        return self.o_b_proj(x, all_reduce_params=self.o_b_all_reduce_params)
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py
@@ -300,11 +300,12 @@ def _rubin_dsv4_o_lora_quantized_input(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +57/-6; `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +26/-15; `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py` modified +10/-8
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py`, `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/module.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22368 - [TRTLLM-16622][perf] DeepSeek-V4.1: CSA2 small-M decode with keys-as-M direct decode, rotated-back output and projection prefetch

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22368
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `8ff2f5ffb6fc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+1318/-157，可读 patch 2516 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +3/-0 (3 lines); hunks: -1895,6 +1895,9 @@ def forward(self, attn_metadata, *args, **kwargs):; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +3/-0 (3 lines); hunks: -1895,6 +1895,9 @@ def forward(self, attn_metadata, *args, **kwargs):; symbols: forward
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1895,6 +1895,9 @@ def forward(self, attn_metadata, *args, **kwargs):
+            join_swa_refresh = getattr(attn_metadata, "join_swa_refresh_fork", None)
+            if join_swa_refresh is not None:
+                join_swa_refresh()
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22866 - [None][feat] BREAKING: Support V4.1 CTX DSpark with unified draft KV

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22866
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`；关联提交 `39a2b2959adf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 54 个文件，+4514/-315，可读 patch 6808 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +45/-6 (51 lines); hunks: -1240,6 +1240,21 @@ def _mhc_split(; -1297,6 +1312,7 @@ def forward(; symbols: _mhc_split, _capture_pass_rows, capture, _mhc_fused_allreduce，涉及 `_mhc_split, _capture_pass_rows, capture`；`tensorrt_llm/_torch/configs/deepseek_v41.py` modified +11/-0 (11 lines); hunks: -592,6 +592,17 @@ def disagg_context_decoder_skipping_enabled(bounded_replay_...; symbols: disagg_context_decoder_skipping_enabled, disagg_context_draft_kv_only_enabled, layout_for_role，涉及 `disagg_context_decoder_skipping_enabled, disagg_context_draft_kv_only_enabled, layout_for_role`；`tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +7/-0 (7 lines); hunks: -45,6 +45,7; -68,11 +69,13 @@ class PassRows:; symbols: PassRows, clear, live_counts, _replay，涉及 `PassRows, clear, live_counts`；`tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +70/-3 (73 lines); hunks: -1181,7 +1181,15 @@ def test_attention_dp_decoder_bounded_replay(; -1235,6 +1243,7 @@ def _decoder_pass_case(; symbols: test_attention_dp_decoder_bounded_replay, _decoder_pass_case, _run_decoder_pass_graph，涉及 `test_attention_dp_decoder_bounded_replay, _decoder_pass_case, _run_decoder_pass_graph`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +45/-6 (51 lines); hunks: -1240,6 +1240,21 @@ def _mhc_split(; -1297,6 +1312,7 @@ def forward(; symbols: _mhc_split, _capture_pass_rows, capture, _mhc_fused_allreduce
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +11/-0 (11 lines); hunks: -592,6 +592,17 @@ def disagg_context_decoder_skipping_enabled(bounded_replay_...; symbols: disagg_context_decoder_skipping_enabled, disagg_context_draft_kv_only_enabled, layout_for_role
  - `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +7/-0 (7 lines); hunks: -45,6 +45,7; -68,11 +69,13 @@ class PassRows:; symbols: PassRows, clear, live_counts, _replay
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +70/-3 (73 lines); hunks: -1181,7 +1181,15 @@ def test_attention_dp_decoder_bounded_replay(; -1235,6 +1243,7 @@ def _decoder_pass_case(; symbols: test_attention_dp_decoder_bounded_replay, _decoder_pass_case, _run_decoder_pass_graph
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` modified +3/-2 (5 lines); hunks: -60,7 +60,7 @@ environment:; -104,7 +104,7 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1240,6 +1240,21 @@ def _mhc_split(
+    def _capture_pass_rows(self, residual: torch.Tensor, live: PassRows) -> None:
+        """Capture live decoder rows into this forward's speculative buffer."""
+        def capture(states: torch.Tensor) -> None:
+            metadata = live.spec_metadata
+            if not live.rows or metadata is None:
+                return
diff -- tensorrt_llm/_torch/configs/deepseek_v41.py
@@ -592,6 +592,17 @@ def disagg_context_decoder_skipping_enabled(bounded_replay_on_generation: bool)
+def disagg_context_draft_kv_only_enabled(spec_config) -> bool:
+    """Whether an explicitly designated context worker only seeds embedded DSpark KV."""
+    mode = getattr(spec_config, "spec_dec_mode", None)
+    return (
+        os.environ.get("TRTLLM_DISAGG_ROLE") == "context"
+        and mode is not None
diff -- tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py
@@ -45,6 +45,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +45/-6; `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +11/-0; `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +7/-0
  - tests: `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +70/-3; `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` modified +3/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con1579_ctx2_dep2_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22099 - [None][perf] MegaMoE CuteDSL integration: one-kernel decode staging, padding rows dropped, EPLB allreduce wait, autotune candidates

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22099
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`；关联提交 `0e2b15a2761a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 59 个文件，+4565/-558，可读 patch 6872 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +56/-2 (58 lines); hunks: -193,7 +193,8 @@ class DSv4RouteNvfp4QuantKernel:; -227,6 +228,7 @@ def __init__(; symbols: DSv4RouteNvfp4QuantKernel, __init__, __call__，涉及 `DSv4RouteNvfp4QuantKernel, __init__, __call__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +56/-2 (58 lines); hunks: -193,7 +193,8 @@ class DSv4RouteNvfp4QuantKernel:; -227,6 +228,7 @@ def __init__(; symbols: DSv4RouteNvfp4QuantKernel, __init__, __call__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py
@@ -193,7 +193,8 @@ class DSv4RouteNvfp4QuantKernel:
-    the rows past the tokens expert -1 and weight 0. ``remap`` writes the bucket ids through an
+    the rows past the tokens expert -1 and weight 0; with ``drop_rows`` the rows past a live-row
+    word's live rows (its padding requests) get them too. ``remap`` writes the bucket ids through an
@@ -227,6 +228,7 @@ def __init__(
+        drop_rows: bool = False,
@@ -243,6 +245,7 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +56/-2
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23127 - [None][test] Consolidate DeepSeek V4 speculative MLA dispatch coverage

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23127
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py`；关联提交 `529f740af593`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+36/-43，可读 patch 120 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py` modified +0/-40 (40 lines); hunks: -921,46 +921,6 @@ def forward_after_warmup(mla, *, attn_metadata, **kwargs):; symbols: forward_after_warmup, test_speculative_decoding_rows_run_on_prims_ts, spy_forward, _dequant_fused，涉及 `forward_after_warmup, test_speculative_decoding_rows_run_on_prims_ts, spy_forward`；`tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` modified +36/-3 (39 lines); hunks: -18,14 +18,18; -49,6 +53,7; symbols: test_deepseek_v4_sparse_mla_single_token_tp4_local_heads_repro, test_deepseek_v4_sparse_mla, record_rows, test_deepseek_v4_sparse_mla_mixed_batch，涉及 `test_deepseek_v4_sparse_mla_single_token_tp4_local_heads_repro, test_deepseek_v4_sparse_mla, record_rows`。
- 代码 diff 细节:
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py` modified +0/-40 (40 lines); hunks: -921,46 +921,6 @@ def forward_after_warmup(mla, *, attn_metadata, **kwargs):; symbols: forward_after_warmup, test_speculative_decoding_rows_run_on_prims_ts, spy_forward, _dequant_fused
  - `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` modified +36/-3 (39 lines); hunks: -18,14 +18,18; -49,6 +53,7; symbols: test_deepseek_v4_sparse_mla_single_token_tp4_local_heads_repro, test_deepseek_v4_sparse_mla, record_rows, test_deepseek_v4_sparse_mla_mixed_batch
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py
@@ -921,46 +921,6 @@ def forward_after_warmup(mla, *, attn_metadata, **kwargs):
-@pytest.mark.parametrize(
-    "generation_seq_len_q",
-    [2, 6, [1, 2, 4]],
-    ids=["mtp_next_n_2", "mtp_next_n_6", "ragged_1_2_4"],
-)
-def test_speculative_decoding_rows_run_on_prims_ts(monkeypatch, generation_seq_len_q):
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py
@@ -18,14 +18,18 @@
+import os
-from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import PrimsTSSparseMlaFmha
+from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import (
+    PrimsTSSparseMlaFmha,
+    get_prims_ts_toolchain_unsupported_reason,
+)
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py` modified +0/-40; `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` modified +36/-3
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_prims_ts_sparse_mla_fmha.py`, `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22880 - [https://nvbugs/7144939][fix] DeepSeek-V4.1: compile row-count-specialized kernels during warmup

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22880
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `593014ea7d32`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+362/-43，可读 patch 663 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0 (11 lines); hunks: -1782,6 +1782,17 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: __init__, prewarm_decode_kernels, _precompute_engram_kv，涉及 `__init__, prewarm_decode_kernels, _precompute_engram_kv`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0 (11 lines); hunks: -1782,6 +1782,17 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: __init__, prewarm_decode_kernels, _precompute_engram_kv
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1782,6 +1782,17 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs)
+    def prewarm_decode_kernels(self, max_num_tokens: int, verify_batches: bool) -> int:
+        """Compile the mHC boundary kernels eager forwards choose by their row count, which a
+        request would otherwise build at the first size that reaches one. ``verify_batches``
+        changes nothing: eager verify batches take the same BF16, non-deferred boundaries."""
+        return sum(
+            hc.prewarm_boundary(max_num_tokens)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23331 - [https://nvbugs/7194672][fix] Declare DeepseekV4ForCausalLM architecture in B200 DeepSeek-V4.1-Flash disagg perf config

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23331
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf/disaggregated/b200_deepseek-v41-flash-fp4_1k1k_con8_ctx1_dep4_gen1_dep4_eplb0_dspark5_ccb-NIXL.yaml`；关联提交 `5194af294f6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+5/-2，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf/disaggregated/b200_deepseek-v41-flash-fp4_1k1k_con8_ctx1_dep4_gen1_dep4_eplb0_dspark5_ccb-NIXL.yaml` modified +5/-0 (5 lines); hunks: -7,6 +7,11; symbols: only，涉及 `only`。
- 代码 diff 细节:
  - `tests/scripts/perf/disaggregated/b200_deepseek-v41-flash-fp4_1k1k_con8_ctx1_dep4_gen1_dep4_eplb0_dspark5_ccb-NIXL.yaml` modified +5/-0 (5 lines); hunks: -7,6 +7,11; symbols: only
- 关键代码摘录:

```diff
diff -- tests/scripts/perf/disaggregated/b200_deepseek-v41-flash-fp4_1k1k_con8_ctx1_dep4_gen1_dep4_eplb0_dspark5_ccb-NIXL.yaml
@@ -7,6 +7,11 @@
+  # Cache-transceiver precheck hint: selects the model class only when no checkpoint
+  # is staged (a staged checkpoint's own DeepseekV41ForCausalLM takes precedence).
+  # DeepseekV41ForCausalLM inherits the KV-cache-manager and transceiver preferences
+  # of this base class.
+  architecture: DeepseekV4ForCausalLM
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf/disaggregated/b200_deepseek-v41-flash-fp4_1k1k_con8_ctx1_dep4_gen1_dep4_eplb0_dspark5_ccb-NIXL.yaml` modified +5/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf/disaggregated/b200_deepseek-v41-flash-fp4_1k1k_con8_ctx1_dep4_gen1_dep4_eplb0_dspark5_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23345 - [https://nvbugs/7191154][docs] Clarify support for DS v4.1 Flash

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23345
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `60960846d78d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+23/-34，可读 patch 97 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +21/-32 (53 lines); hunks: -3630,28 +3630,6 @@ def assert_load_complete(self) -> None:; -3672,8 +3650,8 @@ def _candidate_source_ratio(text: PretrainedConfig, candid...; symbols: assert_load_complete, _candidate_prefilter_is_wired, _candidate_inert_up_to_positions, _candidate_source_ratio，涉及 `assert_load_complete, _candidate_prefilter_is_wired, _candidate_inert_up_to_positions`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +21/-32 (53 lines); hunks: -3630,28 +3630,6 @@ def assert_load_complete(self) -> None:; -3672,8 +3650,8 @@ def _candidate_source_ratio(text: PretrainedConfig, candid...; symbols: assert_load_complete, _candidate_prefilter_is_wired, _candidate_inert_up_to_positions, _candidate_source_ratio
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -3630,28 +3630,6 @@ def assert_load_complete(self) -> None:
-def _candidate_prefilter_is_wired(model_config: ModelConfig[PretrainedConfig]) -> bool:
-    """Whether this build actually runs both prefilter levels for this config.
-    Inspect the lowered ``CSA2Params.layout`` rather than the checkpoint
-    config, because that is the ownership and candidate plan CSA2Indexer reads:
-    the two can disagree, and the interesting direction is a checkpoint that
-    carries the three fields against a ``to_sparse_params`` that does not forward
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +21/-32
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22792 - [TRTLLM-18168][feat] DeepSeek-V4.1: Flash NVFP4 modeling_v2 targets

- 状态/时间: merged / 2026-12-07T07:53:24Z

这份 [PR](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) 为 GB300 上的 Flash NVFP4 分离式部署增加三个手写 ModelingV2 target。完整 git 补丁共 221 个文件、43,819 行 diff（+42,381/−2）。本卡核对了路由、拒绝条件、权重格式、每步分支及精度测试调用方。其余各算子封装与数值用例仅计入文件清单，本次未复跑 GPU 数值验证。

路由识别文本模型，也能识别关闭视觉编码器后复合 checkpoint 的文本部分。它要求 SM103，核对 Flash 的 40 层、隐藏维度 5,120、384 个路由专家及 query LoRA rank 1,280，并逐层检查专家权重是否为 NVFP4。KV 缓存须为 FP8，稀疏注意力须为 CSA2。拒绝条件还检查每页 128 token 以及 candidate-source 层。auto 模式遇到不支持的设置会回到内置模型；测量特定 target 时用 `modeling_v2="require"`，配置不匹配就能在启动时发现。[路由](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py#L74-L159) · [拒绝条件](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py#L100-L160) · [引擎入口](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/_router_index.py#L382-L419)

| Target | 路由接受的并行布局 |
|---|---|
| `dep2` | 上下文端，2 个 rank，attention DP，MoE TP1/EP2。禁止投机解码。 |
| `dep` | 生成端，8 或 32 个 rank，attention DP，MoE TP1，EP 跨全部 rank。 |
| `tep8` | 生成端，8 个 rank，attention TP8 并关闭 attention DP，MoE TP4/EP2。 |

引擎启动时选 target。每个 step 还要按实际行数和请求类型选择注意力路径。`dep` 和 `tep8` 对只有生成请求的 eager step，即使各请求行数不同也可以走 paged decode。超过 4,096 行的 eager step 走通用路径；同宽度的生成 CUDA graph 预热与捕获仍走 paged decode。`dep2` 还要求各请求行数一致。`dep` 的判断如下。

```python
decode = getattr(attn_metadata, "num_contexts", 1) == 0 and (
    step.n <= _PAGED_MAX_ROWS or graph
)
```

[布局选择](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py#L167-L226) · [逐步分派](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py#L1354-L1370) · [分支用例](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_target_select.py)

上游精度测试指定 `require`，用聚合式引擎对每种布局跑 GSM8K。以 `2c9473ea8b8` 为基线时，作者报告 8-rank MegaMoE target 与内置模型的真实 DSpark 接受长度分别为 2.880 和 2.882。另行测量的设备步耗时和 AgentX 吞吐使用固定接受长度，其中 c7000 固定为 1.9。使用这些数字时应保留各自的测量口径和代码版本。下文的双节点 DEP4 压测覆盖另一种并行布局。[精度调用方](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py#L15-L40) · [PR 测量数据及基线](https://github.com/NVIDIA/TensorRT-LLM/pull/22792)

### PR #22971 - [TRTLLM-18337][test] Add multi-node DeepSeek V4.1 Flash stress coverage

- 状态/时间: merged / 2026-12-07T07:53:24Z

这份 [PR](https://github.com/NVIDIA/TensorRT-LLM/pull/22971) 加入双节点 QA，用持续负载检查跨机 KV 传输，并在压测后检查模型回答。完整 git 补丁共 13 个文件、1,738 行 diff（+1,323/−141）。本卡核对了 QA 注册项、两端 worker 配置、请求计数、节点间等待期限及 GSM8K/DSpark 验收。每个节点运行一组四卡 attention DP/EP worker，两端都启用五个 draft 的 DSpark，保证 KV 传输配置相容。每份模型占四个 rank，超出上一张卡的三种 ModelingV2 target 布局。[两端配置](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml) · [QA 注册](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/test_lists/qa/functional/llm_function_multinode.yml)

AIPerf 以并发 512 发起 50,000 次请求，每次输入 8,192 个 token，平均输出 1,024 个 token，取消率设为 10%。先剔除取消请求，计算其余请求的错误率，再从导出记录分别清点取消数和成功数。配置中的下限如下。

```yaml
  min_cancelled_requests: 2500
  # Require sustained decoding even if client cancellation behavior changes.
  min_successful_requests: 40000
```

大量取消时，即使报错率很低，也可能只剩下少量成功解码。合入的 CPU 测试会拒绝这种结果，还单独验证在 metadata 中标注取消的请求。压测结束后，同一组 worker 继续跑 GSM8K。接受长度取总生成 token 数除以重建的总迭代数，要求至少达到 3.0。作者在早期版本 `16e5ae851b` 测到 44,900 个成功请求、5,100 个取消请求；该次测量发生在两端统一启用 DSpark 之前。合入版本的端到端结果仍需双节点实测。[请求覆盖与压测后检查](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/stress_test/disaggregated/test_multinode.py#L395-L464) · [接受长度计算](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/deepseek_v41_gsm8k.py#L183-L222) · [CPU 回归用例](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/unittest/others/test_multinode_stress_gates.py)

### PR #23184 - [None][perf] Blackwell MoE: add CuTe-DSL FusedRouterV4 with TMEM/PDL deadlock fix

- 状态/时间: merged / 2026-12-07T16:33:40Z

Blackwell 上 DeepSeek 的 CuTe-DSL 路由与量化路径复用同一份 BF16 隐状态，使用 TMEM 执行路由，并通过支持条件筛选形状。启用 PDL 时须特别核验同步与存储生命周期。应分别运行有无 PDL 的配置，对齐参考专家编号和权重。

`if supports_fused_router_quant(hidden_states, self.weight):` · [改动源码: `tensorrt_llm/_torch/models/modeling_deepseekv4.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/1056875fdec76c1b264e05e45d7058d354ce8a31/tensorrt_llm/_torch/models/modeling_deepseekv4.py) · [完整补丁 3,537 行，6 个文件，+3378/−17](https://github.com/NVIDIA/TensorRT-LLM/pull/23184/files)

### PR #18345 - [None][fix] two silent DeepSeek-V4 defects: prompt handoff and withheld stream text

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18345
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`；关联提交 `d33ea2ec1ced`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+191/-5，可读 patch 247 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +76/-0 (76 lines); hunks: -288,6 +288,82 @@ def test_deepseek_v4_chat_template_renders_developer_tools_...; symbols: test_deepseek_v4_chat_template_renders_developer_tools_and_latest_reminder, test_deepseek_v4_chat_template_ends_on_handoff_after_trailing_reminder, test_deepseek_v4_chat_template_defers_handoff_past_every_trailing_reminder, test_deepseek_v4_chat_template_keeps_handoff_before_mid_conversation_reminder，涉及 `test_deepseek_v4_chat_template_renders_developer_tools_and_latest_reminder, test_deepseek_v4_chat_template_ends_on_handoff_after_trailing_reminder, test_deepseek_v4_chat_template_defers_handoff_past_every_trailing_reminder`；`tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` modified +55/-5 (60 lines); hunks: -277,6 +277,20 @@ def _render_user_content(message: dict[str, Any]) -> str:; -369,16 +383,55 @@ def _render_message(; symbols: _render_user_content, _only_reminders_follow, _render_message, _map_trailing_system_to_reminder，涉及 `_render_user_content, _only_reminders_follow, _render_message`。
- 代码 diff 细节:
  - `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +76/-0 (76 lines); hunks: -288,6 +288,82 @@ def test_deepseek_v4_chat_template_renders_developer_tools_...; symbols: test_deepseek_v4_chat_template_renders_developer_tools_and_latest_reminder, test_deepseek_v4_chat_template_ends_on_handoff_after_trailing_reminder, test_deepseek_v4_chat_template_defers_handoff_past_every_trailing_reminder, test_deepseek_v4_chat_template_keeps_handoff_before_mid_conversation_reminder
  - `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` modified +55/-5 (60 lines); hunks: -277,6 +277,20 @@ def _render_user_content(message: dict[str, Any]) -> str:; -369,16 +383,55 @@ def _render_message(; symbols: _render_user_content, _only_reminders_follow, _render_message, _map_trailing_system_to_reminder
- 关键代码摘录:

```diff
diff -- tests/unittest/llmapi/test_deepseek_v4_tokenizer.py
@@ -288,6 +288,82 @@ def test_deepseek_v4_chat_template_renders_developer_tools_and_latest_reminder()
+def test_deepseek_v4_chat_template_ends_on_handoff_after_trailing_reminder():
+    """A trailing reminder must not swallow the generation prompt.
+    Clients append transient system messages (task nags, background-task
+    notifications) after the last user turn; those are re-roled to
+    `latest_reminder`. The reminder itself never emits a turn boundary, so
+    without deferring the handoff the prompt ends inside the reminder text with
diff -- tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py
@@ -277,6 +277,20 @@ def _render_user_content(message: dict[str, Any]) -> str:
+def _only_reminders_follow(index: int, messages: list[dict[str, Any]]) -> bool:
+    """True when every message after `index` is a ``latest_reminder``.
+    A reminder carries its own token but never emits a turn boundary, so when
+    reminders are all that remains there is no assistant message for the
+    preceding user turn to hand the floor to. Deferring the handoff past them
+    keeps the prompt ending on it; emitting it early leaves the prompt ending
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +76/-0
  - runtime: `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` modified +55/-5
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23591 - [TRTLLM-18601][fix] Fix GB300 post-merge MPI root launch and _precision import in DeepSeek-V4.1 tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23591
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`；关联提交 `84c1da9754ba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+34/-8，可读 patch 81 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +26/-0 (26 lines); hunks: -63,3 +63,29 @@ def test_deadlines_end_before_the_ci_timeouts(launcher, entry):; symbols: test_deadlines_end_before_the_ci_timeouts, test_mpirun_launchers_allow_root_containers, test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers，涉及 `test_deadlines_end_before_the_ci_timeouts, test_mpirun_launchers_allow_root_containers, test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers`；`tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py` modified +5/-2 (7 lines); hunks: -428,8 +428,11 @@ def check_trtllm_composition(M) -> None:; symbols: check_trtllm_composition，涉及 `check_trtllm_composition`；`tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` modified +1/-0 (1 lines); hunks: -245,6 +245,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks，涉及 `_spawn_ranks`；`tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py` modified +1/-0 (1 lines); hunks: -302,6 +302,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks，涉及 `_spawn_ranks`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +26/-0 (26 lines); hunks: -63,3 +63,29 @@ def test_deadlines_end_before_the_ci_timeouts(launcher, entry):; symbols: test_deadlines_end_before_the_ci_timeouts, test_mpirun_launchers_allow_root_containers, test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py` modified +5/-2 (7 lines); hunks: -428,8 +428,11 @@ def check_trtllm_composition(M) -> None:; symbols: check_trtllm_composition
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` modified +1/-0 (1 lines); hunks: -245,6 +245,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py` modified +1/-0 (1 lines); hunks: -302,6 +302,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py
@@ -63,3 +63,29 @@ def test_deadlines_end_before_the_ci_timeouts(launcher, entry):
+@pytest.mark.parametrize(
+    "launcher",
+    [
+        "flash_nvfp4__sm_103__dep/ops/moe/_cute_dsl_megamoe_nvfp4_op_matrix.py",
+        "ops/moe/_moe_a2a_op_matrix.py",
+        "ops/moe/_moe_a2a_vs_stock.py",
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py
@@ -428,8 +428,11 @@ def check_trtllm_composition(M) -> None:
-    # the MoE tests' helpers (`tests/unittest/_torch/modeling_v2/moe`)
-    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "moe"))
+    # the modeling_v2 test root (`_precision`, `_validating`) and MoE helpers (`_fp4_moe_test_utils`)
+    mv2_tests = Path(__file__).resolve().parents[4]
+    for helper_dir in (mv2_tests, mv2_tests / "moe"):
+        if str(helper_dir) not in sys.path:
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py
@@ -245,6 +245,7 @@ def _spawn_ranks() -> None:
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +26/-0; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py` modified +5/-2; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` modified +1/-0; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23299 - [None][perf] Blackwell MoE: integrate SM103 Low-M tcgen05 FC1/FC2 kernels and M-way parallel Split-K route-quant

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23299
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`, `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`, `tests/unittest/_torch/moe/test_dsv4_route_quant.py`；关联提交 `9622db89d1be`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+5460/-82，可读 patch 6055 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +46/-2 (48 lines); hunks: -1741,11 +1741,17 @@ def full_tp_shared_expert_weights(shared_experts: GatedM...; -1758,6 +1764,36 @@ def full_tp_shared_expert_forward(; symbols: full_tp_shared_expert_weights, full_tp_shared_expert_forward, __init__, _compute_shared_output，涉及 `full_tp_shared_expert_weights, full_tp_shared_expert_forward, __init__`；`tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-0 (6 lines); hunks: -382,6 +382,9 @@ class _AttentionDPEngramEmbeddings:; -1695,6 +1698,9 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; symbols: _AttentionDPEngramEmbeddings, __init__，涉及 `_AttentionDPEngramEmbeddings, __init__`；`tests/unittest/_torch/moe/test_dsv4_route_quant.py` modified +327/-0 (327 lines); hunks: -300,3 +300,330 @@ def run(one_cluster, route_only, weights_dtype):; symbols: run, test_sm103_splitk_route_quant_is_bitwise_and_cuda_graph_safe, _spy_rq，涉及 `run, test_sm103_splitk_route_quant_is_bitwise_and_cuda_graph_safe, _spy_rq`；`tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +69/-0 (69 lines); hunks: -1336,6 +1336,7 @@ def dsv4_route_nvfp4_quant(; -1546,6 +1547,74 @@ def dsv4_route_nvfp4_quant(; symbols: dsv4_route_nvfp4_quant，涉及 `dsv4_route_nvfp4_quant`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +46/-2 (48 lines); hunks: -1741,11 +1741,17 @@ def full_tp_shared_expert_weights(shared_experts: GatedM...; -1758,6 +1764,36 @@ def full_tp_shared_expert_forward(; symbols: full_tp_shared_expert_weights, full_tp_shared_expert_forward, __init__, _compute_shared_output
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-0 (6 lines); hunks: -382,6 +382,9 @@ class _AttentionDPEngramEmbeddings:; -1695,6 +1698,9 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; symbols: _AttentionDPEngramEmbeddings, __init__
  - `tests/unittest/_torch/moe/test_dsv4_route_quant.py` modified +327/-0 (327 lines); hunks: -300,3 +300,330 @@ def run(one_cluster, route_only, weights_dtype):; symbols: run, test_sm103_splitk_route_quant_is_bitwise_and_cuda_graph_safe, _spy_rq
  - `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +69/-0 (69 lines); hunks: -1336,6 +1336,7 @@ def dsv4_route_nvfp4_quant(; -1546,6 +1547,74 @@ def dsv4_route_nvfp4_quant(; symbols: dsv4_route_nvfp4_quant
  - `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +9/-2 (11 lines); hunks: -402,16 +402,23 @@ def _run_shared_moe(; symbols: _run_shared_moe, run_piece
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -1741,11 +1741,17 @@ def full_tp_shared_expert_weights(shared_experts: GatedMLP, piece: int, pieces:
-    x: torch.Tensor, weights, swiglu_limit: Optional[float]
+    x: torch.Tensor,
+    weights,
+    swiglu_limit: Optional[float],
+    *,
+    use_sm103_fast_fc1: bool = False,
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -382,6 +382,9 @@ class _AttentionDPEngramEmbeddings:
+# On SM103, native low-M tcgen05 FC1/FC2 kernels serve un-finalized attention-TP MoE calls up to this many rows
+# (MoEDecodeOptions.sm103_lowm_moe_rows).
+_MOE_SM103_LOWM_ROWS = 48
@@ -1695,6 +1698,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs)
+            sm103_lowm_moe_rows=_MOE_SM103_LOWM_ROWS,
+            sm103_lowm_route_quant=True,
diff -- tests/unittest/_torch/moe/test_dsv4_route_quant.py
@@ -300,3 +300,330 @@ def run(one_cluster, route_only, weights_dtype):
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +46/-2; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-0; `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +69/-0
  - tests: `tests/unittest/_torch/moe/test_dsv4_route_quant.py` modified +327/-0; `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +9/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/moe/test_dsv4_route_quant.py`, `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23500 - [TRTLLM-18168][feat] DeepSeek-V4.1 modeling_v2: multimodal, bounded replay on generation, and default target

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23500
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/a2a_experts.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` 等 112 个文件；关联提交 `ddf97848ee65`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 121 个文件，+11928/-417，可读 patch 14107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` added +1886/-0 (1886 lines); hunks: -0,0 +1,1886; symbols: _Engram, __init__, load, _lookup，涉及 `_Engram, __init__, load`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` added +1668/-0 (1668 lines); hunks: -0,0 +1,1668; symbols: _Engram, __init__, load, _lookup，涉及 `_Engram, __init__, load`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` added +1326/-0 (1326 lines); hunks: -0,0 +1,1326; symbols: _note, _sparse_workspace, StepCtx, _unpublished_history，涉及 `_note, _sparse_workspace, StepCtx`；`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` added +1109/-0 (1109 lines); hunks: -0,0 +1,1109; symbols: _note, StepCtx, _unpublished_history, _swa_plan，涉及 `_note, StepCtx, _unpublished_history`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` added +1886/-0 (1886 lines); hunks: -0,0 +1,1886; symbols: _Engram, __init__, load, _lookup
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` added +1668/-0 (1668 lines); hunks: -0,0 +1,1668; symbols: _Engram, __init__, load, _lookup
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` added +1326/-0 (1326 lines); hunks: -0,0 +1,1326; symbols: _note, _sparse_workspace, StepCtx, _unpublished_history
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` added +1109/-0 (1109 lines); hunks: -0,0 +1,1109; symbols: _note, StepCtx, _unpublished_history, _swa_plan
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` added +404/-0 (404 lines); hunks: -0,0 +1,404; symbols: MegaMoeConfig, local_slots, resolve_megamoe_config, layer_assignments
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py
@@ -0,0 +1,1886 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: deepseek-v4.1-flash-nvfp4 / sm_103 / default (attention-TP path).
+DeepSeek-V4.1-Flash, modelopt MIXED_PRECISION export: 40 layers, hidden 5120,
+64 query heads of dim 512 (one shared KV head), q-LoRA 1280, 384 routed experts
+at top-6 plus one shared expert (intermediate 2304). Routed experts are NVFP4
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py
@@ -0,0 +1,1668 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: deepseek-v4.1-flash-nvfp4 / sm_103 / dep (the generation role at 8 or 32 ranks).
+DeepSeek-V4.1-Flash, modelopt MIXED_PRECISION export: 40 layers, hidden 5120,
+64 query heads of dim 512 (one shared KV head), q-LoRA 1280, 384 routed experts
+at top-6 plus one shared expert (intermediate 2304). Routed experts are NVFP4
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py
@@ -0,0 +1,1326 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` added +1886/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` added +1668/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` added +1326/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` added +1109/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` added +404/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +270/-31
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_remote_tail.py` added +356/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_remote_tail.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23732 - [None][test] Add DeepSeek-V4.1-Flash NVFP4 AgentX Pareto perf-sanity cases

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23732
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7600_ctx7_dep2_gen1_dep32_eplb416_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con84_ctx1_dep2_gen4_tep8_eplb0_dspark5_ccb-NIXL.yaml`；关联提交 `093d544f0bf4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+714/-37，可读 patch 862 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml` added +199/-0 (199 lines); hunks: -0,0 +1,199；`tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7600_ctx7_dep2_gen1_dep32_eplb416_dspark5_ccb-NIXL.yaml` added +195/-0 (195 lines); hunks: -0,0 +1,195；`tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con84_ctx1_dep2_gen4_tep8_eplb0_dspark5_ccb-NIXL.yaml` added +156/-0 (156 lines); hunks: -0,0 +1,156。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml` added +199/-0 (199 lines); hunks: -0,0 +1,199
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7600_ctx7_dep2_gen1_dep32_eplb416_dspark5_ccb-NIXL.yaml` added +195/-0 (195 lines); hunks: -0,0 +1,195
  - `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con84_ctx1_dep2_gen4_tep8_eplb0_dspark5_ccb-NIXL.yaml` added +156/-0 (156 lines); hunks: -0,0 +1,156
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml
@@ -0,0 +1,199 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# DeepSeek-V4.1-Flash NVFP4, AgentX agentic trace replay, disaggregated (GB300).
+# The high-throughput point of the AgentX Pareto:
+#   5 x DEP2 ctx + 1 x DEP8 gen (batch 320, DSpark k=3, MegaMoE CuTe DSL with
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7600_ctx7_dep2_gen1_dep32_eplb416_dspark5_ccb-NIXL.yaml
@@ -0,0 +1,195 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# DeepSeek-V4.1-Flash NVFP4, AgentX agentic trace replay, disaggregated (GB300).
+# The middle point of the AgentX Pareto:
+#   7 x DEP2 ctx + 1 x DEP32 gen (batch 25, DSpark k=5, MegaMoE CuTe DSL with
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con84_ctx1_dep2_gen4_tep8_eplb0_dspark5_ccb-NIXL.yaml
@@ -0,0 +1,156 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml` added +199/-0; `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7600_ctx7_dep2_gen1_dep32_eplb416_dspark5_ccb-NIXL.yaml` added +195/-0; `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con84_ctx1_dep2_gen4_tep8_eplb0_dspark5_ccb-NIXL.yaml` added +156/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7600_ctx7_dep2_gen1_dep32_eplb416_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con84_ctx1_dep2_gen4_tep8_eplb0_dspark5_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22100 - [None][feat] Adaptive EPLB: replicate hot experts and re-route tokens while decoding, with DSv4 + Kimi K3.1 on MegaMoE

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22100
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`, `tests/unittest/_torch/moe/test_dsv4_route_quant.py`；关联提交 `ce45a0387fa4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 127 个文件，+21803/-539，可读 patch 23889 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +44/-18 (62 lines); hunks: -1317,6 +1317,22 @@ def _is_same_tensor_view(a: torch.Tensor, b: torch.Tensor...; -1509,18 +1525,7 @@ def dsv4_route_nvfp4_quant(; symbols: _is_same_tensor_view, _deferred_router_logits, dsv4_route_nvfp4_quant，涉及 `_is_same_tensor_view, _deferred_router_logits, dsv4_route_nvfp4_quant`；`tests/unittest/_torch/moe/test_dsv4_route_quant.py` modified +0/-0 (0 lines)。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +44/-18 (62 lines); hunks: -1317,6 +1317,22 @@ def _is_same_tensor_view(a: torch.Tensor, b: torch.Tensor...; -1509,18 +1525,7 @@ def dsv4_route_nvfp4_quant(; symbols: _is_same_tensor_view, _deferred_router_logits, dsv4_route_nvfp4_quant
  - `tests/unittest/_torch/moe/test_dsv4_route_quant.py` modified +0/-0 (0 lines)
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py
@@ -1317,6 +1317,22 @@ def _is_same_tensor_view(a: torch.Tensor, b: torch.Tensor) -> bool:
+def _deferred_router_logits(deferred_router) -> torch.Tensor:
+    """The FP32 ``[tokens, experts]`` logits of a ``DeferredRouterGemm``: its router GEMM, run apart
+    (as dsv4_route_nvfp4_quant does when it cannot fuse it)."""
+    router_x, weight = deferred_router.x, deferred_router.weight
+    if router_x.shape[0] == 0:
+        return router_x.new_empty((0, weight.shape[0]), dtype=torch.float32)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +44/-18
  - tests: `tests/unittest/_torch/moe/test_dsv4_route_quant.py` modified +0/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/moe/test_dsv4_route_quant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23629 - [None][feat] add modeling v2 support for dsv4.1 sm120

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23629
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/moe_weights.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/__init__.py` 等 50 个文件；关联提交 `5d0bb30d8dc9`
- 自动提取（不是人工审计）: GitHub files API，54 个文件，+5500/-163，可读补丁 6238 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py` added +1445/-0 (1445 lines); hunks: -0,0 +1,1445; symbols: _Engram, __init__, load, _lookup
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py` added +903/-0 (903 lines); hunks: -0,0 +1,903; symbols: _note, StepCtx, _unpublished_history, _replay_compression_batch
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py` added +494/-0 (494 lines); hunks: -0,0 +1,494; symbols: csa2_indexer_decode_plan, _run_group, _dequant_queries, _request_keys
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_fa2_attention.py` added +483/-0 (483 lines); hunks: -0,0 +1,483; symbols: Csa2Fa2Plan, csa2_fa2_workspace, csa2_fa2_plan, _pack_mask
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/cutlass_w4a8_mxfp4_moe.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: dequant_mxfp4_prepared, dequant_mxfp8_swizzled, CutlassW4a8Mxfp4Moe, __call__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/gemm/mxfp8_linear.py` added +184/-0 (184 lines); hunks: -0,0 +1,184; symbols: mxfp8_weight_scales, unswizzle_sf, Mxfp8Linear, __call__
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/test_modeling_v2_cutlass_w4a8_mxfp4_moe.py` added +154/-0 (154 lines); hunks: -0,0 +1,154; symbols: _swizzled, _weights, _call_args, test_cutlass_w4a8_mxfp4_moe_cells
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/test_modeling_v2_csa2_fa2_attention.py` added +124/-0 (124 lines); hunks: -0,0 +1,124; symbols: _step, _run, test_decode_certified_cells, test_context_certified_cells

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py
@@ -0,0 +1,1445 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: deepseek-v4.1-flash (the native release) / sm_120 / tp4, MoE tp2 x ep2.
+DeepSeek-V4.1-Flash as DeepSeek released it: 40 layers, hidden 5120, 64 query heads of dim 512 (one shared KV head),
+q-LoRA 1280, 384 routed experts at top-6 plus one shared expert (intermediate 2304). The routed experts are MXFP4
+(packed E2M1, one UE8M0 scale per 32); attention, the shared expert and the engram projections are block-32 FP8 with
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/attention.py
@@ -0,0 +1,903 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CSA2 attention of deepseek-v4.1-flash, assembled from catalog entries.
+Semantics are the checkpoint reference's `Attention` / `Compressor` / `Indexer` (HF `model.py`); the state
+lives in the engine's `CSA2CacheManager` pools (the allocator), in the row formats of `csa2_pack_rows`:
+* SWA pool, per layer: the last 128 rotated, fp8-quantized `kv` rows;
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py
@@ -0,0 +1,494 @@
```

### PR #23778 - [None][chore] Compile DSv4 dynamic sparse MLA SwapsMmaAb FMHA kernels with NVRTC instead of cubins

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23778
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py`；关联提交 `d026f8a9deb1`
- 自动提取（不是人工审计）: GitHub files API，148 个文件，+243/-873，可读补丁 1847 行。

- `tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py` modified +7/-4 (11 lines); hunks: -969,21 +969,24 @@ def observed_indexer(*args, **kwargs) -> torch.Tensor:; symbols: observed_indexer, test_deepseek_v4_sparse_mla_single_token_tp4_local_heads_repro
- `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/kernelMetaInfo.h` modified +0/-280 (280 lines); hunks: -6236,21 +6236,9 @@ extern unsigned char const FmhaSm100fKernel_QkvBfloat16OB...; -6263,24 +6251,12 @@ extern unsigned char const FmhaSm100fKernel_QkvBfloat16O...
- `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` modified +79/-18 (97 lines); hunks: -43,7 +43,7; -302,6 +302,45 @@ def _eager_gemm_max_rows(config: DecoderRunnerConfig, mappi...; symbols: _eager_gemm_max_rows, _generation_draft_lens, DecoderWarmup, _run_attention_warmup
- `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/kernelMetaInfoSm100f.h` modified +0/-70 (70 lines); hunks: -91,21 +91,9; -118,24 +106,12
- `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/kernelMetaInfoSm107.h` modified +0/-70 (70 lines); hunks: -816,22 +816,10; -870,26 +858,14
- `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaKernels.h` modified +31/-6 (37 lines); hunks: -327,16 +327,35 @@ class TllmGenFmhaKernel; -372,6 +391,10 @@ class TllmGenFmhaKernel; symbols: TllmGenFmhaKernel
- `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/dummy_requests.py` modified +6/-1 (7 lines); hunks: -113,12 +113,17 @@ def create_warmup_request(; -300,7 +305,7 @@ def blocks_for_seq(num_tokens: int) -> int:; symbols: create_warmup_request, blocks_for_seq
- `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/FmhaSm100fKernel_QkvBfloat16OBfloat16H512HVPerCta128PagedKvDenseDynamicTokenSparseP1MultiCtasKvCgaVarSeqQ16Kv128StaticSwapsAbForGen.cubin.tar.zst` removed +0/-3 (3 lines); hunks: -1,3 +0,0

```diff
diff -- tests/unittest/_torch/attention/sparse/deepseek_v4/test_deepseek_v4_sparse_mla.py
@@ -969,21 +969,24 @@ def observed_indexer(*args, **kwargs) -> torch.Tensor:
-def test_deepseek_v4_sparse_mla_single_token_tp4_local_heads_repro():
+# 16 local heads is the TP=4 Flash shape. With a single one-token request the
+# dynamic sparse SwapsMmaAb autotuner halves the Q tile when it can, so 8, 16 and
+# 32 heads run the Q8 (full and half tile) and Q16 kernels.
+@pytest.mark.parametrize("local_num_heads", [8, 16, 32])
+def test_deepseek_v4_sparse_mla_single_token_tp4_local_heads_repro(local_num_heads: int):
diff -- cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/kernelMetaInfo.h
@@ -6236,21 +6236,9 @@ extern unsigned char const FmhaSm100fKernel_QkvBfloat16OBfloat16H256PagedKvSlidi
-extern unsigned char const FmhaSm100fKernel_QkvBfloat16OBfloat16H512HVPerCta128PagedKvDenseDynamicTokenSparseP1MultiCtasKvCgaVarSeqQ16Kv128StaticSwapsAbForGen_cubin[];
-extern unsigned char const FmhaSm100fKernel_QkvBfloat16OBfloat16H512HVPerCta128PagedKvDenseDynamicTokenSparseP1MultiCtasKvCgaVarSeqQ32Kv128StaticSwapsAbForGen_cubin[];
-extern unsigned char const FmhaSm100fKernel_QkvBfloat16OBfloat16H512HVPerCta128PagedKvDenseDynamicTokenSparseP1MultiCtasKvCgaVarSeqQ8Kv128StaticSwapsAbForGen_cubin[];
-extern unsigned char const FmhaSm100fKernel_QkvBfloat16OBfloat16H512HVPerCta128PagedKvDenseDynamicTokenSparseP1MultiCtasKvVarSeqQ16Kv128StaticSwapsAbForGen_cubin[];
-extern unsigned char const FmhaSm100fKernel_QkvBfloat16OBfloat16H512HVPerCta128PagedKvDenseDynamicTokenSparseP1MultiCtasKvVarSeqQ32Kv128StaticSwapsAbForGen_cubin[];
-extern unsigned char const FmhaSm100fKernel_QkvBfloat16OBfloat16H512HVPerCta128PagedKvDenseDynamicTokenSparseP1MultiCtasKvVarSeqQ8Kv128StaticSwapsAbForGen_cubin[];
diff -- tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py
@@ -43,7 +43,7 @@
```

### PR #23779 - [None][perf] DeepSeek-V4.1: use denser window-parameterized DecoderPassGraph buckets to reduce padding waste

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23779
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_prefill_bcg.py`；关联提交 `ea9898d8ef49`
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+79/-28，可读补丁 180 行。

- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_prefill_bcg.py` modified +50/-10 (60 lines); hunks: -3,20 +3,43; -36,12 +59,29 @@ def test_encoder_select(counts, want):; symbols: test_decoder_pass_buckets, test_decoder_buckets_match_stock, test_decoder_pass_buckets_rejects_nonpositive_window, test_encoder_select
- `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +20/-0 (20 lines); hunks: -62,6 +62,7; -536,6 +537,25 @@ def bounded_replay_tokens(required_window: int) -> int:; symbols: bounded_replay_tokens, decoder_pass_buckets, encoder_replay_enabled
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py` modified +1/-9 (10 lines); hunks: -32,6 +32,7; -57,15 +58,6 @@ def forks_in_capture() -> bool:; symbols: forks_in_capture, decoder_pass_buckets, PassLive
- `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +1/-9 (10 lines); hunks: -31,6 +31,7; -90,15 +91,6 @@ def live_counts(self) -> Iterator[None]:; symbols: live_counts, decoder_pass_buckets, PassGraphPool

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_prefill_bcg.py
@@ -3,20 +3,43 @@
+from bisect import bisect_left
+from types import SimpleNamespace
+from typing import TYPE_CHECKING, cast
+from unittest.mock import Mock
+from tensorrt_llm._torch.configs.deepseek_v41 import decoder_pass_buckets
+if TYPE_CHECKING:
diff -- tensorrt_llm/_torch/configs/deepseek_v41.py
@@ -62,6 +62,7 @@
+    "decoder_pass_buckets",
@@ -536,6 +537,25 @@ def bounded_replay_tokens(required_window: int) -> int:
+def decoder_pass_buckets(window: int, max_rows: int) -> tuple[int, ...]:
+    """Return window-aligned decoder graph buckets and the exact row limit.
+    Small batches step by one window and midsize batches by two to limit
+    padding. Large batches use progressively wider gaps to limit captures.
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py
@@ -32,6 +32,7 @@
```

### PR #22659 - [None][feat] DeepSeek-V4.1: CSA2 PrimTS sparse MLA provider, default on SM100/SM103/SM107

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22659
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_staged_context.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py`, `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py`, `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/test_accuracy.py` 等 16 个文件；关联提交 `e0375d72e685`
- 自动提取（不是人工审计）: GitHub files API，73 个文件，+15523/-1123，可读补丁 17968 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py` modified +14/-4 (18 lines); hunks: -137,12 +137,22 @@ def route(; symbols: route
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_staged_context.py` modified +5/-2 (7 lines); hunks: -51,13 +51,16 @@ def _backend(heads: int, device):; symbols: _backend
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py` modified +1/-1 (2 lines); hunks: -308,7 +308,7 @@ def _quantized_gemm(data, a_scale, weight, scale_sw, alpha,...; symbols: _quantized_gemm
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_mxfp8_linear.py` modified +0/-0 (0 lines)
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_sparse_decode.py` modified +0/-0 (0 lines)
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py` modified +0/-0 (0 lines)
- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py` modified +2/-2 (4 lines); hunks: -166,7 +166,7 @@ def _run_mmmu(self, moe_config=None):; -201,7 +201,7 @@ def _run(self, mocker, dspark, moe_config=None, draft_moe_ba...; symbols: _run_mmmu, _run
- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/test_accuracy.py` modified +2/-2 (4 lines); hunks: -61,7 +61,7 @@ def test_gsm8k(self, mocker):; -81,7 +81,7 @@ def test_block_reuse_encoder_recovery(self):; symbols: test_gsm8k, test_block_reuse_encoder_recovery

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py
@@ -137,12 +137,22 @@ def route(
-    # The pools are the engine's CSA2CacheManager's, in the byte formats the
-    # target's ops write (an fp8 sliding window, fp4 compressed rows).
-    if kv_cache_quant_algo != QuantAlgo.FP8:
+    # The pools are the engine's CSA2CacheManager's, in the byte formats the target's ops write:
+    # a sliding window of 528-byte fp8 records with a UE8M0 scale per 32 channels, and fp4
+    # compressed rows. The manager allocates those records for kv_cache_config.dtype
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_staged_context.py
@@ -51,13 +51,16 @@ def _backend(heads: int, device):
+        # The native provider by name: under auto selection a TRTLLM_CSA2_COMPUTE_BACKEND override would
+        # choose the provider, and this operator runs only native FP8 staging.
-            attn = _BACKENDS[key] = create_attention(
+            attn = create_attention(
-                sparse_params=CSA2Params(), kv_cache_dtype="fp8",
+                sparse_params=CSA2Params(compute_backend="trtllm"), kv_cache_dtype="fp8_ds_mla",
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py
@@ -308,7 +308,7 @@ def _quantized_gemm(data, a_scale, weight, scale_sw, alpha, out=None, native_eag
```

### PR #23819 - [https://nvbugs/7233094][fix] Remove redundant PDL exit barrier and launch_dependents in DSv4RouteNvfp4QuantKernel

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23819
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`；关联提交 `b17b8100fd1e`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+93/-11，可读补丁 136 行。

- `tests/unittest/_torch/moe/test_dsv4_route_quant.py` modified +81/-0 (81 lines); hunks: -719,3 +719,84 @@ def test_route_only_runs_a_deferred_router_gemm(num_tokens):; symbols: test_route_only_runs_a_deferred_router_gemm, test_large_batch_pdl_warp_scoring_has_no_exit_barrier, _compile_with_ptx
- `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +12/-11 (23 lines); hunks: -14,11 +14,7; -379,9 +375,10 @@ def kernel(; symbols: kernel, num_rows, quantize

```diff
diff -- tests/unittest/_torch/moe/test_dsv4_route_quant.py
@@ -719,3 +719,84 @@ def test_route_only_runs_a_deferred_router_gemm(num_tokens):
+@pytest.mark.skipif(
+    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
+    reason="SM103 non-table PDL specialization test requires SM 10.3",
+)
+@torch.inference_mode()
+def test_large_batch_pdl_warp_scoring_has_no_exit_barrier(tmp_path, monkeypatch):
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py
@@ -14,11 +14,7 @@
-from tensorrt_llm._torch.kernels.blackwell.utils import (
-    TRTLLM_ENABLE_PDL,
-    griddepcontrol_launch_dependents,
-    griddepcontrol_wait,
-)
+from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL, griddepcontrol_wait
```

### PR #24000 - [https://nvbugs/7244940][fix] [https://nvbugs/7244933] Check cross-host peer memory before DeepSeek-V4.1 startup

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24000
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` 等 9 个文件；关联提交 `7678eda0ecef`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+478/-99，可读补丁 892 行。

- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +215/-4 (219 lines); hunks: -1,16 +1,15; -132,3 +131,215 @@ def test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_help...; symbols: test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers, test_accuracy_worker_placement, run, test_peer_memory_uses_worker_hosts
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` modified +72/-4 (76 lines); hunks: -143,6 +143,74 @@ def _is_megamoe(model_config: ModelConfig, llm_args: Option...; -344,7 +412,7 @@ def dep2_refused(model_config: ModelConfig, llm_args: Option...; symbols: _is_megamoe, require_peer_memory, _split_desc, dep2_refused
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py` modified +2/-1 (3 lines); hunks: -37,7 +37,7; -71,6 +71,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` modified +2/-1 (3 lines); hunks: -217,7 +217,7; -1812,6 +1812,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +2/-1 (3 lines); hunks: -175,7 +175,7; -1515,6 +1515,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py` modified +2/-1 (3 lines); hunks: -202,7 +202,7; -2021,6 +2021,7 @@ def __init__(self, model_config: ModelConfig):; symbols: __init__
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_small_m_opt_in.py` modified +2/-0 (2 lines); hunks: -77,6 +77,8 @@ def shell_init(self, model, *args, **kwargs):; symbols: shell_init
- `tests/integration/defs/accuracy/modeling_v2/mistral_large4/_common.py` modified +2/-26 (28 lines); hunks: -52,6 +52,7; -169,31 +170,6 @@ def _phase_timing(timings: dict, phase: str):; symbols: _phase_timing, _skip_unsupported_lamport_placement, _Nvfp4Target, serving

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py
@@ -1,16 +1,15 @@
-"""The family's multi-rank launchers (`_v41_launch`): the ranks get the checkout on PYTHONPATH only when it is the
-tensorrt_llm this process imports (CI runs an unbuilt checkout beside an installed wheel; the checkout first on the
-path broke every rank's import), and every launcher's deadline plus the grace stays below the CI timeouts around it."""
+"""DeepSeek-V4.1 multi-rank launch paths, timeouts and peer memory requirements."""
+from unittest.mock import MagicMock, Mock
-__extra_import_path__ = ["."]
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py
@@ -143,6 +143,74 @@ def _is_megamoe(model_config: ModelConfig, llm_args: Optional[TorchLlmArgs]) ->
+def require_peer_memory(model_config: ModelConfig) -> None:
+    """Check the actual TP placement collectively at construction, before creating workspaces."""
+    import torch
+    from cuda.bindings import driver as cuda
+    from tensorrt_llm._torch.distributed.communicator import Distributed
+    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py
@@ -37,7 +37,7 @@
```

### PR #23510 - [None][feat] DeepSeek-V4/V4.1 RL support: deterministic mhc_pre_mapping and allow_partial_loading

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23510
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`；关联提交 `10b407080418`
- 自动提取（不是人工审计）: GitHub files API，14 个文件，+1925/-204，可读补丁 2769 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +557/-124 (681 lines); hunks: -29,6 +29,7; -441,8 +442,42 @@ def _copy_deepseek_v4_fused_a_weight_scale(; symbols: _copy_deepseek_v4_fused_a_weight_scale, _routed_moe_scale_names_from_model_config, _remap_deepseek_v4_checkpoint_keys, _rename_layer_subkey
- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +230/-24 (254 lines); hunks: -102,6 +102,7; -304,11 +305,10 @@ def forward_live_rows(states, positions, destination):; symbols: forward_live_rows, load_weights, _rename_and_validate_weights
- `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +54/-7 (61 lines); hunks: -3,7 +3,7; -161,8 +161,28 @@ def load_draft_weights(self, weights, weight_mapper=None) -...; symbols: load_draft_weights, post_load_weights, load_weights, load_image_weight
- `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +682/-0 (682 lines); hunks: -3876,3 +3876,685 @@ def after_attention():; symbols: after_attention, test_deepseek_v41_partial_loading_skips_missing_modules_and_keeps_unexpected_audit, _FakeNorm, __init__

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -29,6 +29,7 @@
+import inspect
@@ -441,8 +442,42 @@ def _copy_deepseek_v4_fused_a_weight_scale(
+_ROUTED_MOE_WEIGHT_SCALE_ALGOS = frozenset(
+    algo
+    for algo in (
+        getattr(QuantAlgo, "W4A16_MXFP4", None),
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -102,6 +102,7 @@
+    _has_raw_deepseek_v4_keys,
@@ -304,11 +305,10 @@ def forward_live_rows(states, positions, destination):
-    def load_weights(self, weights):
-        """Load one complete attention subtree with exact key coverage."""
-        if len(weights) != 1:
-            raise ValueError("CSA2 attention expects one checkpoint weight dictionary")
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py
@@ -3,7 +3,7 @@
```

### PR #23806 - [None][feat] DeepSeek-V4.1: add opt-in CEP2 modeling_v2 context target

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23806
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/cp_plan.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/weights.py` 等 28 个文件；关联提交 `103ef1603f0c`
- 自动提取（不是人工审计）: GitHub files API，33 个文件，+3968/-45，可读补丁 4304 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py` added +1475/-0 (1475 lines); hunks: -0,0 +1,1475; symbols: _Engram, __init__, load, _lookup
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py` added +1017/-0 (1017 lines); hunks: -0,0 +1,1017; symbols: _note, _sparse_workspace, StepCtx, _publish_mask
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/test_modeling_v2_cep2_attention_cp.py` added +536/-0 (536 lines); hunks: -0,0 +1,536; symbols: _Kvm, __init__, pool, step_table
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/cp_plan.py` added +239/-0 (239 lines); hunks: -0,0 +1,239; symbols: AttentionCpEntry, AttentionCpPlan, __post_init__, num_requests
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/test_cp_plan.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: _plan, _covered_rows, test_split_chunk_covers_every_row_once_with_aligned_interiors, test_split_rotates_tail_with_request_key
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/weights.py` added +142/-0 (142 lines); hunks: -0,0 +1,142; symbols: padded_inter, load_experts, scalar, load
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` modified +100/-0 (100 lines); hunks: -27,6 +27,8; -424,6 +426,104 @@ def dep2_refused(model_config: ModelConfig, llm_args: Opti...; symbols: dep2_refused, cep2_refused, dep_refused
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_routing.py` modified +57/-1 (58 lines); hunks: -44,6 +44,10; -71,6 +75,11; symbols: _sm120_vision_config, resolve

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/modeling.py
@@ -0,0 +1,1475 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: deepseek-v4.1-flash-nvfp4 / sm_103 / cep2 (the context role, opt-in).
+DeepSeek-V4.1-Flash, modelopt MIXED_PRECISION export: 40 layers, hidden 5120,
+64 query heads of dim 512 (one shared KV head), q-LoRA 1280, 384 routed experts
+at top-6 plus one shared expert (intermediate 2304). Routed experts are NVFP4
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/attention.py
@@ -0,0 +1,1017 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CSA2 attention of deepseek-v4.1-flash, assembled from catalog entries.
+Semantics are the checkpoint reference's `Attention` / `Compressor` / `Indexer` (HF `model.py`); the state
+lives in the engine's `CSA2CacheManager` pools (the allocator), in the row formats of `csa2_pack_rows`:
+* SWA pool, per layer: the last 128 rotated, fp8-quantized `kv` rows;
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__cep2/test_modeling_v2_cep2_attention_cp.py
@@ -0,0 +1,536 @@
```

### PR #24188 - [None][perf] modeling_v2 deepseek_v41 sm_120: MoE decode ops at 1..128 rows

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24188
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.h`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouterOp.cpp` 等 18 个文件；关联提交 `424bd4fb0486`
- 自动提取（不是人工审计）: GitHub files API，18 个文件，+4486/-36，可读补丁 2265 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py` added +2421/-0 (2421 lines)
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu` added +674/-0 (674 lines); hunks: -0,0 +1,674
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/moe_decode.py` added +396/-0 (396 lines); hunks: -0,0 +1,396; symbols: _zeros, routed_scratch, route_memory, shared_counters
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/test_modeling_v2_moe_decode.py` added +279/-0 (279 lines); hunks: -0,0 +1,279; symbols: experts, weights, router, clear_rows
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/shared_decode.py` added +256/-0 (256 lines); hunks: -0,0 +1,256; symbols: _tm, _quant_rows_128, _xq_kernel, _gate_up_kernel
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouterOp.cpp` added +153/-0 (153 lines); hunks: -0,0 +1,153
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/modeling.py` modified +64/-22 (86 lines); hunks: -21,11 +21,17; -143,6 +149,8; symbols: _SharedExpert, __init__, post_load, forward_decode
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.h` added +82/-0 (82 lines); hunks: -0,0 +1,82

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/csrc/dsv4FusedRouter.cu
@@ -0,0 +1,674 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/moe_decode.py
@@ -0,0 +1,396 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The MoE sub-layer's decode ops at 1..128 rows, the two units ``_Layer._ffn`` runs side by side:
+* ``dsv4_fused_router_sm12x_moe`` (main stream): the router and this rank's routed experts in two launches, the fused
+  router (``csrc/dsv4FusedRouter.cu``) and the persistent fc1 + fc2 kernel (``kernels/moe/routed_decode.py``).
+* ``shared_decode_fp8_1x128`` (side stream): this rank's piece of the shared expert in three small Triton launches
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/moe/test_modeling_v2_moe_decode.py
@@ -0,0 +1,279 @@
```

### PR #23935 - [None][fix] DeepSeek-V4.1: isolate Sinkhorn graph capture and bound indexer work

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23935
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py` 等 10 个文件；关联提交 `3ff769a61bfe`
- 自动提取（不是人工审计）: GitHub files API，26 个文件，+462/-138，可读补丁 1387 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_packed.py` modified +15/-10 (25 lines); hunks: -10,7 +10,7; -22,6 +22,7; symbols: csa2_indexer_plan, tile_rows, _run_group
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_decode.py` modified +23/-0 (23 lines); hunks: -161,6 +161,29 @@ def test_prefill_certified_cells(cell, certifying): # noqa:...; symbols: test_prefill_certified_cells, test_paged_prefill_respects_logits_budget, track_tile, test_deepgemm_masked_table_replaces_the_mask_launch
- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +12/-3 (15 lines); hunks: -1533,7 +1533,6 @@ def forward(; -1843,21 +1842,28 @@ def _apply_fused_engram(; symbols: forward, _apply_fused_engram
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py` modified +11/-3 (14 lines); hunks: -16,7 +16,9; -686,9 +688,9 @@ def is_valid(; symbols: is_valid, Csa2IndexerTopkPrefill, __call__, reference
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/ops/attention/csa2_indexer_sm120.py` modified +7/-4 (11 lines); hunks: -92,7 +92,7 @@ def _run_group(; -107,16 +107,19 @@ def _run_group(; symbols: _run_group
- `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_packed.py` modified +11/-0 (11 lines); hunks: -109,6 +109,17 @@ def test_unmapped_pages_are_never_picked():; symbols: test_unmapped_pages_are_never_picked, test_packed_plan_bounds_padded_storage, test_rejections
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` modified +6/-4 (10 lines); hunks: -239,11 +239,11 @@ def _per_rows(ctx: StepCtx, key, make):; -380,6 +380,7 @@ def __init__(self, cfg, layer_idx: int, mapping):; symbols: _per_rows, _prefill_tile, _chunk_consts, __init__
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` modified +3/-0 (3 lines); hunks: -21,6 +21,7; -571,6 +572,7 @@ def __init__(self, cfg, layer_idx: int, mapping):; symbols: __init__, _index_topk

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_packed.py
@@ -10,7 +10,7 @@
-rows): request pieces of at most `budget // columns(width)` rows, merged while a group stays within `chunk` rows
+rows): request pieces sized for the padded logits allocation, merged while a group stays within `chunk` rows
@@ -22,6 +22,7 @@
+from tensorrt_llm._torch.attention.backends.sparse.params import mqa_logits_tile_rows
@@ -49,24 +50,25 @@ def csa2_indexer_plan(
+    def tile_rows(width: int) -> int:
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/test_modeling_v2_csa2_indexer_decode.py
@@ -161,6 +161,29 @@ def test_prefill_certified_cells(cell, certifying):  # noqa: F811
+def test_paged_prefill_respects_logits_budget(monkeypatch):
+    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention import (
+        csa2_indexer_decode,
+    )
+    pool, table, pos, rid, q, w = _inputs(1, [range(256, 289)], [289])
+    args = (q, w, pos, rid, pool, table, 1, TOPK, 296)
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1533,7 +1533,6 @@ def forward(
```

### PR #24298 - [https://nvbugs/7265040][fix] Remove personal fork branch reference from DeepSeek V4.1 routed_decode.py header

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24298
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py`；关联提交 `6cca60bf9511`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+1/-2，可读补丁 10 行。

- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py` modified +1/-2 (3 lines); hunks: -17,8 +17,7

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_mxfp4__sm_120__tp4_moe_tp2_ep2/kernels/moe/routed_decode.py
@@ -17,8 +17,7 @@
-# Sections 2 and 4 are proposed upstream: https://github.com/nvchenghaoz/flashinfer, branch
-# chenghao/sm12x-moe-fc12-fused.
+# Sections 2 and 4 are proposed upstream to FlashInfer.
```

### PR #23537 - [https://nvbugs/7149686][fix] Reduce DeepSeek V4 mixed-step host overhead and release checkpoint page cache in trtllm-bench

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23537
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；关联提交 `d1090a4f55d0`
- 自动提取（不是人工审计）: GitHub files API，22 个文件，+678/-123，可读补丁 1342 行。

- `tensorrt_llm/_torch/attention/backends/sparse/csa2/backend.py` modified +9/-16 (25 lines); hunks: -60,15 +60,6; -459,12 +450,11 @@ def forward(self, q, k, v, metadata, forward_args=None, **...; symbols: _fresh_forward_args, _fused_context_supported, forward, sparse_attn_predict
- `tests/unittest/_torch/attention/sparse/csa2/test_backend.py` modified +13/-11 (24 lines); hunks: -2968,7 +2968,10 @@ def test_native_fp8_quantized_attention(; -3021,11 +3024,12 @@ def test_native_fp8_quantized_attention(; symbols: test_native_fp8_quantized_attention, observe, run
- `tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py` modified +4/-5 (9 lines); hunks: -216,7 +216,7 @@ def _prepare_sparse_forward_args(; -234,7 +234,7 @@ def _prepare_sparse_forward_args(; symbols: _prepare_sparse_forward_args, forward
- `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +4/-2 (6 lines); hunks: -13,7 +13,7; -1738,6 +1738,7 @@ def test_the_pair_takes_one_phase_each_and_a_mixed_step_to...; symbols: test_the_pair_takes_one_phase_each_and_a_mixed_step_together
- `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +2/-2 (4 lines); hunks: -629,8 +629,8 @@ def fake_forward(self, *args, **kwargs):; symbols: fake_forward, test_deepseek_v4_moe_auto_backend_on_blackwell

```diff
diff -- tensorrt_llm/_torch/attention/backends/sparse/csa2/backend.py
@@ -60,15 +60,6 @@
-def _fresh_forward_args(args: AttentionForwardArgs) -> AttentionForwardArgs:
-    """``dataclasses.replace(args)`` without re-running its init: every field of the slots
-    dataclass is an init field, so copying the slots is the same shallow copy."""
-    fresh = object.__new__(AttentionForwardArgs)
-    for name in AttentionForwardArgs.__slots__:
-        setattr(fresh, name, getattr(args, name))
diff -- tests/unittest/_torch/attention/sparse/csa2/test_backend.py
@@ -2968,7 +2968,10 @@ def test_native_fp8_quantized_attention(
-    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
+    from tensorrt_llm._torch.attention.backends.interface import (
+        AttentionForwardArgs,
+        AttentionInputType,
+    )
@@ -3021,11 +3024,12 @@ def test_native_fp8_quantized_attention(
diff -- tensorrt_llm/_torch/attention/backends/sparse/deepseek_v4/backend.py
@@ -216,7 +216,7 @@ def _prepare_sparse_forward_args(
```

### PR #24130 - [TRTLLM-18820][feat] Accept prompt_embeds on DeepSeek-V4 and Qwen4-Exp

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24130
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_deepseekv4.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py`；关联提交 `5bfcc1c93279`
- 自动提取（不是人工审计）: GitHub files API，9 个文件，+222/-18，可读补丁 428 行。

- `tensorrt_llm/_torch/models/modeling_deepseekv4.py` modified +14/-0 (14 lines); hunks: -4189,6 +4189,20 @@ class DeepseekV4ForCausalLM(SpecDecOneEngineForCausalLM[D...; symbols: DeepseekV4ForCausalLM, prompt_embeds_config_unsupported_reason, prompt_embeds_model_inputs, supports_ragged_verification
- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +2/-0 (2 lines); hunks: -4528,6 +4528,8 @@ class DeepseekV41ForCausalLM(DeepseekV4ForCausalLM):; symbols: DeepseekV41ForCausalLM
- `tests/unittest/_torch/modeling/test_modeling_deepseekv4.py` modified +29/-0 (29 lines); hunks: -57,6 +57,7; -1467,6 +1468,11 @@ def test_deepseek_v4_sanity(; symbols: test_deepseek_v4_sanity

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv4.py
@@ -4189,6 +4189,20 @@ class DeepseekV4ForCausalLM(SpecDecOneEngineForCausalLM[DeepseekV4Model, Pretrai
+    supports_prompt_embeds = True
+    def prompt_embeds_config_unsupported_reason(self) -> Optional[str]:
+        """Engram configs stay refused until they are validated with embedding rows."""
+        if self.model.use_engram:
+            return "Engram has not been validated with prompt_embeds"
+        return None
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -4528,6 +4528,8 @@ class DeepseekV41ForCausalLM(DeepseekV4ForCausalLM):
+    # Not validated with prompt_embeds, with or without Engram.
+    supports_prompt_embeds = False
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv4.py
@@ -57,6 +57,7 @@
+from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
@@ -1467,6 +1468,11 @@ def test_deepseek_v4_sanity(
+    torch.manual_seed(0)
+    with torch.no_grad():
```

### PR #24155 - [None][test] Refactor model-specific MoE unit tests by functionality

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24155
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/models/deepseek_v41/__init__.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/__init__.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/dsv4_router_test_utils.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py` 等 11 个文件；关联提交 `30daa873030d`
- 自动提取（不是人工审计）: GitHub files API，48 个文件，+2288/-2614，可读补丁 5924 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py` renamed +74/-121 (195 lines); hunks: -4,6 +4,13; -14,23 +21,6; symbols: _make_inputs, _stock_logits, _alloc_bundle, _check_staged_live_rows
- `tests/unittest/_torch/moe/models/deepseek_v41/test_parallel_moe.py` renamed +171/-14 (185 lines); hunks: -12,7 +12,11; -27,7 +31,20; symbols: _RoutedExperts, _shared_fp8_reference, dequantize_weight, _nvfp4_input
- `tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py` added +98/-0 (98 lines); hunks: -0,0 +1,98; symbols: _init_worker, _local_mpi_topology, parallel_moe_executor
- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_moe_gate.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: test_deepseek_v4_gate_defers_to_fused_router_quant, _spy
- `tests/unittest/_torch/moe/models/kimi_k3/general/test_moe_gate.py` renamed +6/-71 (77 lines); hunks: -1,48 +1,28; -103,48 +83,3 @@ def test_fused_route_quant_matches_unfused_chain(num_tokens):; symbols: _GateConfig, _dense_weights, test_fused_routing_matches_eager_reference, test_fused_route_quant_matches_unfused_chain
- `tests/unittest/_torch/moe/models/deepseek_v41/test_deepseek_v41_moe_reference.py` added +44/-0 (44 lines); hunks: -0,0 +1,44; symbols: _ReferenceRouting, __init__, apply, _nvfp4_input
- `tests/unittest/_torch/moe/models/deepseek_v41/routing/dsv4_router_test_utils.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: _make_inputs
- `tests/unittest/_torch/moe/models/deepseek_v41/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2

```diff
diff -- tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py
@@ -4,6 +4,13 @@
+from _torch.moe.models.deepseek_v41.routing.dsv4_router_test_utils import (
+    HIDDEN_SIZE,
+    NUM_EXPERTS,
+    ROUTED_SCALING_FACTOR,
+    TOP_K,
+    _make_inputs,
diff -- tests/unittest/_torch/moe/models/deepseek_v41/test_parallel_moe.py
@@ -12,7 +12,11 @@
-"""Quantized DS-V4.1 routed/shared MoE parity with real MPI reductions."""
+"""Check DeepSeek V4.1 native expert parallelism and shared expert reduction.
+Use pytest to spawn local workers. For external MPI, select cases that match the
+world size and use node-major rank placement. Each rank needs all local GPUs.
+"""
@@ -27,7 +31,20 @@
diff -- tests/unittest/_torch/moe/models/deepseek_v41/test_mpi_fixtures.py
@@ -0,0 +1,98 @@
```

### PR #24150 - [None][test] Trim DeepSeek-V4 and CSA2 KV transfer matrices to representative scenarios

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24150
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py`；关联提交 `4cec06ce9817`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+138/-101，可读补丁 291 行。

- `tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py` modified +85/-71 (156 lines); hunks: -452,48 +452,71 @@ def run_deepseek_v4_transfer_test(; -751,52 +774,43 @@ def copy_bytes(dst: int, src: int, size: int, kind) -> None:; symbols: run_deepseek_v4_transfer_test, test_deepseek_v4_kv_transfer, copy_bytes, test_deepseek_v4_kv_transfer_uneven_pp

```diff
diff -- tests/unittest/disaggregated/test_deepseek_v4_kv_transfer.py
@@ -452,48 +452,71 @@ def run_deepseek_v4_transfer_test(
-TEST_CONFIGS = [
-    # (ctx_tp, ctx_pp, gen_tp, gen_pp, ctx_enable_dp, gen_enable_dp, test_id)
-    # Basic
-    (1, 1, 1, 1, False, False, "tp1_pp1"),
-    (2, 1, 2, 1, False, False, "tp2_pp1"),
-    (1, 2, 1, 2, False, False, "pp2_symmetric"),
```

### PR #24212 - [None][test] Run the DeepSeek-V4.1 1017 export in L0 and warm the checkpoint each case loads

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24212
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py`, `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_nvfp4__sm_103__cep2/test_accuracy.py`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7600_ctx7_dep2_gen1_dep32_eplb416_dspark5_ccb-NIXL.yaml` 等 6 个文件；关联提交 `ae7bedf43b80`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+144/-93，可读补丁 808 行。

- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py` modified +7/-8 (15 lines); hunks: -12,8 +12,10; -23,11 +25,8; symbols: _DeepseekV41Gate
- `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` modified +6/-6 (12 lines); hunks: -3,15 +3,15; -20,7 +20,7 @@ server_configs:
- `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml` modified +4/-4 (8 lines); hunks: -15,9 +15,9 @@ metadata:; -131,7 +131,7 @@ worker_config:
- `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7600_ctx7_dep2_gen1_dep32_eplb416_dspark5_ccb-NIXL.yaml` modified +4/-4 (8 lines); hunks: -15,9 +15,9 @@ metadata:; -127,7 +127,7 @@ worker_config:
- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/flash_nvfp4__sm_103__cep2/test_accuracy.py` modified +6/-1 (7 lines); hunks: -24,6 +24,7; -84,7 +85,11 @@ def _check_split_long_context(llm: LLM) -> None:; symbols: _check_split_long_context, TestModelingV2DeepseekV41FlashNvfp4Sm103Cep2
- `tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con84_ctx1_dep2_gen4_tep8_eplb0_dspark5_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -14,9 +14,9 @@ metadata:; -102,7 +102,7 @@ worker_config:

```diff
diff -- tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py
@@ -12,8 +12,10 @@
-"""Shared harness for the deepseek_v41 modeling_v2 accuracy targets (DeepSeek-V4.1-Flash-NVFP4 on GB300, and the
-native DeepSeek-V4.1-Flash release on RTX PRO 6000).
+"""Shared harness for the DeepSeek-V4.1 modeling_v2 accuracy targets.
+GB300 uses DeepSeek-V4.1-Flash-1017-NVFP4, except cep2, which uses DeepSeek-V4.1-Flash-NVFP4. RTX PRO 6000
+uses the native DeepSeek-V4.1-Flash release.
@@ -23,11 +25,8 @@
diff -- tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml
@@ -3,15 +3,15 @@
-# TestDeepSeekV41::test_gsm8k_dspark[nvfp4-tp4 / nvfp4-dp4] runs: TEP4
+# TestDeepSeekV41::test_gsm8k_dspark runs with the 1017 checkpoint: TEP4
-  model_name: deepseek_v41_flash_nvfp4_dspark
+  model_name: deepseek_v41_flash_1017_nvfp4_dspark
@@ -20,7 +20,7 @@ server_configs:
-    model_name: "deepseek_v41_flash_nvfp4_dspark"
diff -- tests/scripts/perf-sanity/disaggregated/gb300_deepseek-v41-flash-fp4-dspark_agentx_con7000_ctx5_dep2_gen1_dep8_eplb384_dspark3_ccb-NIXL.yaml
@@ -15,9 +15,9 @@ metadata:
```

### PR #23818 - [None][perf] Extend SM103 CuTe CTA scoring, fix the FusedRouterV4 2-CTA deadlock and stage mHC folds with TMA

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23818
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_fused_router_quant.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py`；关联提交 `826e1af1a917`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+805/-236，可读补丁 1620 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py` modified +86/-2 (88 lines); hunks: -2,8 +2,11; -69,6 +72,80 @@ def _assert_equal(actual, expected):; symbols: _assert_equal, test_sm103_high_m_cta_scoring_graph, run, test_large_batch_pdl_warp_scoring_has_no_exit_barrier
- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py` modified +30/-14 (44 lines); hunks: -2,6 +2,8; -11,6 +13,7; symbols: test_fused_router_quant_shared_sf_replicas_and_unrouted, test_fused_router_quant_cuda_graph_replay_pdl_no_deadlock, _alloc_staged
- `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_fused_router_quant.py` modified +69/-66 (135 lines); hunks: -25,6 +25,7; -36,8 +37,6; symbols: _atomic_add_global_i32, _tcgen05_before_sync, _tmem_ld32, _mapa_u32
- `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +9/-4 (13 lines); hunks: -47,8 +47,7; -1465,6 +1464,12 @@ def dsv4_route_nvfp4_quant(; symbols: dsv4_route_nvfp4_quant

```diff
diff -- tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py
@@ -2,8 +2,11 @@
+from unittest.mock import patch
+from utils.quantized_activation import assert_mxfp8_close, assert_nvfp4_close
@@ -69,6 +72,80 @@ def _assert_equal(actual, expected):
+@pytest.mark.parametrize("num_tokens", [1281, 8191])
+@torch.inference_mode()
+def test_sm103_high_m_cta_scoring_graph(num_tokens: int) -> None:
diff -- tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_fused_router_quant.py
@@ -2,6 +2,8 @@
+from typing import Any
@@ -11,6 +13,7 @@
+from utils.quantized_activation import assert_nvfp4_close
@@ -382,16 +385,18 @@ def test_fused_router_quant_shared_sf_replicas_and_unrouted() -> None:
+@pytest.mark.timeout(120, method="thread")
-    """Back-to-back CUDA Graph replay at >74 clusters with chained PDL-to-PDL launches.
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_fused_router_quant.py
@@ -25,6 +25,7 @@
```

### PR #24136 - [None][fix] Release DFlash arenas, DeepSeek-V4.1 pass graphs, H2D/staging caches, and Peft handles on teardown

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24136
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`；关联提交 `232ed0865c57`
- 自动提取（不是人工审计）: GitHub files API，12 个文件，+351/-19，可读补丁 549 行。

- `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +47/-5 (52 lines); hunks: -99,18 +99,48 @@ class PassGraphPool:; -153,14 +183,25 @@ def __init__(self, body: Callable[..., HCState], pool: Pas...; symbols: PassGraphPool, __init__, acquire, release
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py` modified +46/-5 (51 lines); hunks: -80,16 +80,46 @@ class PassGraphPool:; -140,13 +170,24 @@ def __init__(; symbols: PassGraphPool, __init__, acquire, release
- `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +11/-0 (11 lines); hunks: -1335,6 +1335,17 @@ def _forward_bcg(; symbols: _forward_bcg, clear_blocks_cuda_graph, _encoder_body
- `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0 (11 lines); hunks: -2249,6 +2249,17 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: __init__, clear_blocks_cuda_graph, prewarm_decode_kernels

```diff
diff -- tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py
@@ -99,18 +99,48 @@ class PassGraphPool:
+        self._abandoned = False
+            self._abandoned = False
-    def release(self) -> None:
+    def release(
+        self, *, release_nccl_window_owners: bool = True, abandon_nccl_window_owners: bool = False
+    ) -> None:
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py
@@ -80,16 +80,46 @@ class PassGraphPool:
+        self._abandoned = False
+            self._abandoned = False
-    def release(self) -> None:
+    def release(
+        self, *, release_nccl_window_owners: bool = True, abandon_nccl_window_owners: bool = False
+    ) -> None:
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py
@@ -1335,6 +1335,17 @@ def _forward_bcg(
```

### PR #23337 - [https://nvbugs/7191571][fix] Initialize TRTLLM-Gen MoE route-map padding slots to -1

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23337
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py`, `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py`；关联提交 `7ff0010b0ac3`
- 自动提取（不是人工审计）: GitHub files API，29 个文件，+1188/-80，可读补丁 1863 行。

- `tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py` modified +8/-0 (8 lines); hunks: -127,6 +127,9 @@ def _assert_trtllm_gen_layout(ids: torch.Tensor, tables: tor...; -228,6 +231,11 @@ def _assert_same_tables(got, want, ids, top_k, local_start,...; symbols: _assert_trtllm_gen_layout, _clustered_inputs, _assert_same_tables
- `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py` modified +5/-6 (11 lines); hunks: -1002,12 +1002,13 @@ def route_with_tables(; -1096,9 +1097,7 @@ def quantize(; symbols: route_with_tables, quantize
- `tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py` modified +1/-0 (1 lines); hunks: -295,6 +295,7

```diff
diff -- tests/unittest/_torch/moe/models/deepseek_v41/routing/test_dsv4_route_quant.py
@@ -127,6 +127,9 @@ def _assert_trtllm_gen_layout(ids: torch.Tensor, tables: torch.Tensor):
+        for c in range(num_ctas):
+            pad = p2t[t, limits[c] : (c + 1) * tile]
+            assert pad.numel() == 0 or torch.all(pad == -1)
@@ -228,6 +231,11 @@ def _assert_same_tables(got, want, ids, top_k, local_start, routing_tiles):
+            limits = tables[t, 3, :num_ctas].cpu().tolist()
+            p2t_cpu = tables[t, 1].cpu()
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_quant.py
@@ -1002,12 +1002,13 @@ def route_with_tables(
-                    limit = (cta + 1) * tile
+                    cta_end = (cta + 1) * tile
-                    if end < limit:
-                        limit = end
+                    limit = end if end < cta_end else cta_end
+                    for p in cutlass.range(limit, cta_end):
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/dsv4_route_one.py
@@ -295,6 +295,7 @@
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
