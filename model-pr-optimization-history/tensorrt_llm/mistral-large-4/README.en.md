# TensorRT-LLM Mistral Large 4 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/source/deployment-guide/deployment-guide-for-mistral-large-4-on-trtllm.md` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/configs/mistral_large4.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/common.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/csrc/CMakeLists.txt` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/deployment.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/draft.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/vp_markov.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#22263](https://github.com/NVIDIA/TensorRT-LLM/pull/22263), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_cluster_radix_topk_decode.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_ds_mla_sparse_decode_kernel.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_dspark_ctx_kernels.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_dspark_draft_kernels.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_dspark_vp_markov_kernels.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fp8_mqa_logits_prefill_kernel.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_indexer_k_cache_update_kernel.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378), [#23636](https://github.com/NVIDIA/TensorRT-LLM/pull/23636), [#23711](https://github.com/NVIDIA/TensorRT-LLM/pull/23711) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport_topology.py` | [#23711](https://github.com/NVIDIA/TensorRT-LLM/pull/23711), [#24000](https://github.com/NVIDIA/TensorRT-LLM/pull/24000) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_radix_topk_decode.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_widen_softcap_kernel.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tep/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tep/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tep/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/attention/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/attention/_convert_req_index_to_workspace_kernel.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/comm/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/comm/_moe_lamport_kernel.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/gemm/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/gemm/_layer_norm_fp8_quantize_kernel.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/gemm/_mxfp8_quant_triton.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/gemm/_v_up_fp8_quantize_kernel.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/moe/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/kernels/moe/_moe_finalize_kernel.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/activation/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/activation/triton_widen_softcap.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/attention/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/attention/convert_req_index_to_workspace.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/attention/flash_mla_sparse_ctx.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/comm/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/comm/_moe_workspace.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/comm/a2a_moe_combine.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/comm/a2a_moe_dispatch.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/comm/allgather_list.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/comm/lamport_moe_combine.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/comm/lamport_moe_dispatch.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/comm/moe_combine.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/comm/moe_dispatch.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/gemm/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/gemm/layer_norm_fp8_block_scale_linear.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/gemm/mla_v_up_fp8_block_scale_linear.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/moe/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/ops/moe/moe_finalize.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tep/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tep/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tep/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/csrc/ml4DsaHistTopK.cu` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/csrc/ml4DsaHistTopK.h` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/csrc/ml4DsaHistTopKOp.cpp` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/fake_ops.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/comm/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/comm/_symm_logits_gather_kernel.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/gemm/__init__.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/gemm/_ml4_ix_q_fused_dsl.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/gemm/_ml4_mx_gemv_dsl.py` | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) |
| ... | 199 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f) on 2026-12-26
- Git-traced PRs: 16
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 17
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) | merged | [None][feat] Mistral Large 4: carry feat/mistral-large-4 onto main | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` |
| 2026-12-07 | [#23408](https://github.com/NVIDIA/TensorRT-LLM/pull/23408) | merged | [https://nvbugs/7201582][fix] Correct fused FP8 GEMV helper imports | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py` |
| 2026-12-08 | [#23373](https://github.com/NVIDIA/TensorRT-LLM/pull/23373) | merged | [None][test] Fix Mistral Large 4 GB300 perf-sanity wiring and add AgentX Pareto cases | `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` |
| 2026-12-09 | [#23379](https://github.com/NVIDIA/TensorRT-LLM/pull/23379) | merged | [None][refactor] Complete llmapi/engine_client and executor layering file moves | `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`, `tensorrt_llm/executor/result.py`, `tensorrt_llm/llmapi/engine_client/result.py` |
| 2026-12-10 | [#23124](https://github.com/NVIDIA/TensorRT-LLM/pull/23124) | merged | [None][perf] Shorten decode CUDA graph capture at startup | `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` |
| 2026-12-10 | [#23628](https://github.com/NVIDIA/TensorRT-LLM/pull/23628) | merged | [TRTLLM-18614][feat] Add GenerationExecutorGrpcProxy as a gRPC peer of the ZMQ executor proxy | `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py`, `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` |
| 2026-12-11 | [#22263](https://github.com/NVIDIA/TensorRT-LLM/pull/22263) | merged | [None][feat] Mass merge back MiniMax-M3.1-Flash runtime optimizations for Rubin (SM107) | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` |
| 2026-12-14 | [#23711](https://github.com/NVIDIA/TensorRT-LLM/pull/23711) | merged | [https://nvbugs/7222241][fix] Guard Mistral Large 4 cross-host Lamport communication | `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport_topology.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py` |
| 2026-12-14 | [#23901](https://github.com/NVIDIA/TensorRT-LLM/pull/23901) | merged | [https://nvbugs/7219416][fix] Stream Mistral Large 4 checkpoint shard reads across node-local ranks | `tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weight_table.py` |
| 2026-12-14 | [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) | merged | [None][test] Enable Pyrefly missing-attribute checks in tests | `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`, `tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py`, `tensorrt_llm/_torch/pyexecutor/py_executor.py` |
| 2026-12-16 | [#24000](https://github.com/NVIDIA/TensorRT-LLM/pull/24000) | merged | [https://nvbugs/7244940][fix] [https://nvbugs/7244933] Check cross-host peer memory before DeepSeek-V4.1 startup | `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport_topology.py`, `tests/integration/defs/accuracy/modeling_v2/mistral_large4/_common.py` |
| 2026-12-16 | [#23636](https://github.com/NVIDIA/TensorRT-LLM/pull/23636) | merged | [https://nvbugs/7201579][fix] Use fresh OS-assigned TCPStore for MPI Lamport and DeepGEMM process-group rendezvous | `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/comm/_lamport.py` |
| 2026-12-17 | [#24024](https://github.com/NVIDIA/TensorRT-LLM/pull/24024) | merged | [None][test] Move Kimi K3 kernel tests and Mistral Large 4 FP8 sweeps to post-merge | `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/gemm/test_modeling_v2_fp8_prequantized_swap_ab_gemm.py` |
| 2026-12-17 | [#23773](https://github.com/NVIDIA/TensorRT-LLM/pull/23773) | merged | [None][test] Route Modeling V2 large op cells to post-merge via post_merge marker | `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_cute_dsl_ds_mla_sparse_decode.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_flash_mla_sparse_prefill.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/activation/test_modeling_v2_tanh_softcap.py` |
| 2026-12-18 | [#24021](https://github.com/NVIDIA/TensorRT-LLM/pull/24021) | merged | [TRTLLM-18345][test] Stress Mistral Large 4 across two GB300 nodes | `tests/integration/defs/stress_test/disaggregated/configs/mistral_large4_1p1d_tep4.yaml` |
| 2026-12-19 | [#23934](https://github.com/NVIDIA/TensorRT-LLM/pull/23934) | merged | [TRTLLM-17266][refactor] Register tool and reasoning parsers with shared NameRegistry and add DeepSeek-V3.1 / MiniMax-M2 auto coverage | `tensorrt_llm/serve/tool_parser/mistral_large_4_parser.py`, `tensorrt_llm/llmapi/reasoning/mistral_large_4.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_parsers.py` |
| 2026-12-22 | [#23378](https://github.com/NVIDIA/TensorRT-LLM/pull/23378) | merged | [None][perf] Mistral Large 4 SM107: Modeling V2 DEP/TEP/TP optimizations, native ISS csrc, and tests | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/moe/_ml4_moe_dsl.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` |

## Per-PR Diff Audit Cards

### PR #21693 - [None][feat] Mistral Large 4: carry feat/mistral-large-4 onto main

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21693
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-mistral-large-4-on-trtllm.md`, `tensorrt_llm/_torch/configs/mistral_large4.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/common.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/draft.py` and 165 files; associated commits `55e235f0637b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 246 files, +49538/-156, 46432 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` added +4751/-0 (4751 lines); `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` added +1779/-0 (1779 lines); hunks: -0,0 +1,1779; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2, touching `_prefill_logits_budget, _step_common, _layer_views`; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` added +1759/-0 (1759 lines); hunks: -0,0 +1,1759; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2, touching `_prefill_logits_budget, _step_common, _layer_views`; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` added +1719/-0 (1719 lines); hunks: -0,0 +1,1719; symbols: _layer_views, MistralLarge4TpModelingV2, __init__, initialize_dummy_state, touching `_layer_views, MistralLarge4TpModelingV2, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` added +4751/-0 (4751 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` added +1779/-0 (1779 lines); hunks: -0,0 +1,1779; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` added +1759/-0 (1759 lines); hunks: -0,0 +1,1759; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` added +1719/-0 (1719 lines); hunks: -0,0 +1,1719; symbols: _layer_views, MistralLarge4TpModelingV2, __init__, initialize_dummy_state
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/modeling.py` added +1674/-0 (1674 lines); hunks: -0,0 +1,1674; symbols: _layer_views, MistralLarge4TpModelingV2, __init__, initialize_dummy_state
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py
@@ -0,0 +1,1779 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: mistral-large-4-nvfp4 / sm_103 / dep, native text and image inference.
+72 layers, hidden 6144, 64 query heads. Attention is MLA without a q-LoRA (`wq` straight to
+64 x 128), a 512-wide latent plus a 64-wide rope key, and DeepSeek Sparse Attention: an
+indexer on the 44 `index_sharing == 'full'` layers selects 2048 positions per query row and
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py
@@ -0,0 +1,1759 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: mistral-large-4-nvfp4 / sm_107 / dep, native text and image inference.
+72 layers, hidden 6144, 64 query heads. Attention is MLA without a q-LoRA (`wq` straight to
+64 x 128), a 512-wide latent plus a 64-wide rope key, and DeepSeek Sparse Attention: an
+indexer on the 44 `index_sharing == 'full'` layers selects 2048 positions per query row and
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py
@@ -0,0 +1,1719 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` added +4751/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` added +1779/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` added +1759/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` added +1719/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/modeling.py` added +1674/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tep/modeling.py` added +1669/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py` added +1353/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23408 - [https://nvbugs/7201582][fix] Correct fused FP8 GEMV helper imports

- Status/date: merged / 2026-12-07T08:53:39Z

The Mistral Large 4 fused FP8 quantize/GEMV helper still imported Blackwell PTX utilities from their retired package. Both imports follow the relocated kernels package. Import the target module and build its Blackwell specialization before testing GEMV output; the patch changes package resolution.

`from tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils import mma_sync` · [Changed source: `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/47be4fd2ea4bd7c271560d613c42e7f7b4940d87/tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py) · [Full patch, 15 lines, 1 files, +2/−2](https://github.com/NVIDIA/TensorRT-LLM/pull/23408/files)

### PR #23373 - [None][test] Fix Mistral Large 4 GB300 perf-sanity wiring and add AgentX Pareto cases

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23373
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` and 6 files; associated commits `fbf13a49fe09`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +416/-3, 497 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138; `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` added +65/-0 (65 lines); hunks: -0,0 +1,65; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ worker_config:; -101,6 +102,7 @@ worker_config:.
- Code diff details:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138
  - `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` added +65/-0 (65 lines); hunks: -0,0 +1,65
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ worker_config:; -101,6 +102,7 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ worker_config:; -101,6 +102,7 @@ worker_config:
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml
@@ -0,0 +1,138 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# Mistral Large 4 NVFP4 (MistralLarge4ForCausalLM) on GB300, AgentX agentic
+# trace-replay benchmark — high-concurrency peak-throughput Pareto frontier point
+# (`a_2p1d_c360a` from final_bd54aa6bb3_x90):
+#   - 2P1D: 2 x DEP4 ctx (2 nodes, 8 GPUs) + 1 x DEP8 gen (2 nodes, 8 GPUs) = 16 GPUs,
diff -- tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml
@@ -0,0 +1,138 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# Mistral Large 4 NVFP4 (MistralLarge4ForCausalLM) on GB300, AgentX agentic
+# trace-replay benchmark — medium-concurrency Pareto frontier point
+# (`b_dep4_2xtp4_c64` from final_bd54aa6bb3_x90):
+#   - 1P2D: 1 x DEP4 ctx (1 node, 4 GPUs) + 2 x TP4 gen (2 nodes, 8 GPUs) = 12 GPUs,
diff -- tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml
@@ -0,0 +1,65 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` added +138/-0; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml` added +138/-0; `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` added +65/-0; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` renamed +1/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23379 - [None][refactor] Complete llmapi/engine_client and executor layering file moves

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23379
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`; associated commits `b2ae439b0d05`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 177 files, +7212/-6233, 16231 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +1/-1 (2 lines); hunks: -29,11 +29,11; `tensorrt_llm/executor/result.py` modified +52/-1500 (1552 lines); hunks: -1,1516 +1,68; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__, touching `_SpecDecCounters, CompletionOutput, __getstate__`; `tensorrt_llm/llmapi/engine_client/result.py` added +1517/-0 (1517 lines); hunks: -0,0 +1,1517; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__, touching `_SpecDecCounters, CompletionOutput, __getstate__`; `tensorrt_llm/llmapi/mpi_session.py` modified +63/-1414 (1477 lines); hunks: -1,1418 +1,67; symbols: _is_forwarded_env, MPINodeState, task, is_initialized, touching `_is_forwarded_env, MPINodeState, task`.
- Code diff details:
  - `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +1/-1 (2 lines); hunks: -29,11 +29,11
  - `tensorrt_llm/executor/result.py` modified +52/-1500 (1552 lines); hunks: -1,1516 +1,68; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__
  - `tensorrt_llm/llmapi/engine_client/result.py` added +1517/-0 (1517 lines); hunks: -0,0 +1,1517; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__
  - `tensorrt_llm/llmapi/mpi_session.py` modified +63/-1414 (1477 lines); hunks: -1,1418 +1,67; symbols: _is_forwarded_env, MPINodeState, task, is_initialized
  - `tensorrt_llm/executor/mpi_session.py` added +1418/-0 (1418 lines); hunks: -0,0 +1,1418; symbols: _is_forwarded_env, MPINodeState, task, is_initialized
- Key code excerpts:

```diff
diff -- tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py
@@ -29,11 +29,11 @@
+from tensorrt_llm.executor.mpi_session import get_mpi_world_size, split_mpi_env
-from tensorrt_llm.llmapi.mpi_session import get_mpi_world_size, split_mpi_env
diff -- tensorrt_llm/executor/result.py
@@ -1,1516 +1,68 @@
-import asyncio
-import dataclasses
-import json
-import math
-import time
-import traceback
diff -- tensorrt_llm/llmapi/engine_client/result.py
@@ -0,0 +1,1517 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+import asyncio
+import dataclasses
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +1/-1
  - runtime: `tensorrt_llm/executor/result.py` modified +52/-1500; `tensorrt_llm/llmapi/engine_client/result.py` added +1517/-0; `tensorrt_llm/llmapi/mpi_session.py` modified +63/-1414; `tensorrt_llm/executor/mpi_session.py` added +1418/-0; `tensorrt_llm/llmapi/engine_client/ray_executor.py` added +1019/-0; `tensorrt_llm/executor/ray/executor.py` modified +13/-995
- Risk and verification: The selected diff files include tests in `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23124 - [None][perf] Shorten decode CUDA graph capture at startup

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23124
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`; associated commits `ef6f0449afa5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 86 files, +2174/-195, 3601 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` modified +1/-1 (2 lines); hunks: -14,7 +14,7 @@ hardware:; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py` modified +45/-4 (49 lines); hunks: -38,6 +38,7; -203,7 +204,8; symbols: _build_step_args, _ctx_uncached_token_indptrs, _indexer_prefill_chunks, _layer_attention, touching `_build_step_args, _ctx_uncached_token_indptrs, _indexer_prefill_chunks`.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` modified +1/-1 (2 lines); hunks: -14,7 +14,7 @@ hardware:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py` modified +45/-4 (49 lines); hunks: -38,6 +38,7; -203,7 +204,8; symbols: _build_step_args, _ctx_uncached_token_indptrs, _indexer_prefill_chunks, _layer_attention
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/modeling.py` modified +33/-2 (35 lines); hunks: -5647,8 +5647,8 @@ class K3DSparkWorker(SpecWorkerBase):; -6653,6 +6653,37 @@ def _seed_generation_slot(self, slot: int, position: int,...; symbols: K3DSparkWorker, __init__, _seed_generation_slot, _reseed_warmup_generation_slots
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml
@@ -14,7 +14,7 @@ hardware:
-  server_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772
+  server_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772 TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGE
diff -- tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml
@@ -40,7 +40,7 @@ environment:
-  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 ENROOT_ALLOW_DEV=yes TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772
+  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 ENROOT_ALLOW_DEV=yes TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772 TLLM_CUDA_GRAPH_S
diff -- tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml
@@ -40,7 +40,7 @@ environment:
-  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 ENROOT_ALLOW_DEV=yes TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772
+  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 ENROOT_ALLOW_DEV=yes TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772 TLLM_CUDA_GRAPH_S
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py
@@ -38,6 +38,7 @@
+from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import IndexerPrefillChunkMetadata
@@ -203,7 +204,8 @@
-    per-row KV windows."""
+    per-row KV windows, and the indexer's prefill chunks."""
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` modified +1/-1; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py` modified +45/-4; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/modeling.py` modified +33/-2; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/worker.py` modified +31/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py` modified +10/-5; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py` modified +10/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23628 - [TRTLLM-18614][feat] Add GenerationExecutorGrpcProxy as a gRPC peer of the ZMQ executor proxy

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23628
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py`; associated commits `48b814138dcb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +5834/-91, 3821 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py` modified +3/-1 (4 lines); hunks: -58,7 +58,9 @@ def test_hf_config_lookup_names_the_native_format_only_for_mis...; symbols: test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4, touching `test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4`; `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py` modified +1/-0 (1 lines); hunks: -66,6 +66,7 @@ def _llm(model_dir, checkpoint_format, generation_config="auto"):; symbols: _llm, touching `_llm`; `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` added +2608/-0 (2608 lines); `tensorrt_llm/llmapi/engine_client/grpc/session.py` modified +127/-1 (128 lines); hunks: -49,6 +49,18; -196,7 +208,13 @@ async def __anext__(self) -> DecodedRow:; symbols: _retry_scope_for_phase, __anext__, SessionClient, __init__, touching `_retry_scope_for_phase, __anext__, SessionClient`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py` modified +3/-1 (4 lines); hunks: -58,7 +58,9 @@ def test_hf_config_lookup_names_the_native_format_only_for_mis...; symbols: test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4
  - `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py` modified +1/-0 (1 lines); hunks: -66,6 +66,7 @@ def _llm(model_dir, checkpoint_format, generation_config="auto"):; symbols: _llm
  - `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` added +2608/-0 (2608 lines)
  - `tensorrt_llm/llmapi/engine_client/grpc/session.py` modified +127/-1 (128 lines); hunks: -49,6 +49,18; -196,7 +208,13 @@ async def __anext__(self) -> DecodedRow:; symbols: _retry_scope_for_phase, __anext__, SessionClient, __init__
  - `tensorrt_llm/llmapi/engine_client/zmq_wire.py` modified +104/-24 (128 lines); hunks: -26,7 +26,7; -64,6 +64,23; symbols: proxy_decode_raw_frame, finalize_step_responses, _finalize_group
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py
@@ -58,7 +58,9 @@ def test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4(
-    llm_module.BaseLLM._try_load_hf_model_config(SimpleNamespace(args=args))
+    llm_module.BaseLLM._try_load_hf_model_config(
+        SimpleNamespace(args=args, _hf_model_dir=None, _is_remote_engine_frontend=False)
+    )
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py
@@ -66,6 +66,7 @@ def _llm(model_dir, checkpoint_format, generation_config="auto"):
+        _is_remote_engine_frontend=False,
diff -- tensorrt_llm/llmapi/engine_client/grpc/session.py
@@ -49,6 +49,18 @@
+_KNOWN_FINISH_REASONS: frozenset[int] = frozenset(
+    {
+        int(pb.common_pb2.FINISH_REASON_NOT_FINISHED),
+        int(pb.common_pb2.FINISH_REASON_END_ID),
+        int(pb.common_pb2.FINISH_REASON_STOP_SEQUENCE),
+        int(pb.common_pb2.FINISH_REASON_LENGTH),
diff -- tensorrt_llm/llmapi/engine_client/zmq_wire.py
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py` modified +3/-1; `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py` modified +1/-0
  - runtime: `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` added +2608/-0; `tensorrt_llm/llmapi/engine_client/grpc/session.py` modified +127/-1; `tensorrt_llm/llmapi/engine_client/zmq_wire.py` modified +104/-24; `tensorrt_llm/llmapi/llm.py` modified +97/-16; `tensorrt_llm/llmapi/engine_client/executor.py` modified +95/-15; `tensorrt_llm/llmapi/engine_client/grpc/request_mapper.py` modified +63/-9
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22263 - [None][feat] Mass merge back MiniMax-M3.1-Flash runtime optimizations for Rubin (SM107)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22263
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py`; associated commits `cd49dcbf4497`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 261 files, +15449/-9287, 31396 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py` modified +2/-9 (11 lines); hunks: -41,14 +41,8 @@ def prebuild(; -58,8 +52,7 @@ def prebuild(; symbols: prebuild, touching `prebuild`; `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py` modified +9/-1 (10 lines); hunks: -79,8 +79,16 @@ def sample(refined, spec_metadata, batch_size, *, num_contexts):; symbols: sample, touching `sample`; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` modified +2/-0 (2 lines); hunks: -55,7 +55,9 @@ def _sample_block_draft_tokens(; symbols: _sample_block_draft_tokens, touching `_sample_block_draft_tokens`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py` modified +2/-9 (11 lines); hunks: -41,14 +41,8 @@ def prebuild(; -58,8 +52,7 @@ def prebuild(; symbols: prebuild
  - `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py` modified +9/-1 (10 lines); hunks: -79,8 +79,16 @@ def sample(refined, spec_metadata, batch_size, *, num_contexts):; symbols: sample
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` modified +2/-0 (2 lines); hunks: -55,7 +55,9 @@ def _sample_block_draft_tokens(; symbols: _sample_block_draft_tokens
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py
@@ -41,14 +41,8 @@ def prebuild(
-    setter = getattr(dspark, "set_ancestral_block_override", None)
-    if (
-        why is None
-        and setter is not None
-        and owner is not None
-        and owner is not draw_ancestral_block
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py
@@ -79,8 +79,16 @@ def sample(refined, spec_metadata, batch_size, *, num_contexts):
+    # Called as DFlashWorker's draft loop calls it, ``logits_refined`` included.
-        draft, logits, draft_hidden_flat, {"first_prev_tokens": anchors}, metadata, 0, 2
+        draft,
+        logits,
+        draft_hidden_flat,
+        {"first_prev_tokens": anchors},
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py
@@ -55,7 +55,9 @@ def _sample_block_draft_tokens(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py` modified +2/-9; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` modified +2/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py` modified +9/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23711 - [https://nvbugs/7222241][fix] Guard Mistral Large 4 cross-host Lamport communication

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23711
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport_topology.py`, `tests/integration/defs/accuracy/modeling_v2/mistral_large4/_common.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py`; associated commits `f5f636e12a07`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +513/-14, 622 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py` modified +356/-3 (359 lines); hunks: -2,18 +2,26; -131,7 +139,11 @@ def get_buffer(self, peer, shape, dtype):; symbols: get_buffer, gather_on_one_host, test_build_workspace_aborts_before_buffer_allocation_and_rendezvous
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport_topology.py` added +120/-0 (120 lines); hunks: -0,0 +1,120; symbols: _fabric_domain, _export_fabric_handle, _gather, check_lamport_topology
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py` modified +7/-5 (12 lines); hunks: -32,6 +32,7; -155,7 +156,7 @@ def build_workspace(; symbols: build_workspace
- `tests/integration/defs/accuracy/modeling_v2/mistral_large4/_common.py` modified +30/-4 (34 lines); hunks: -69,9 +69,7; -171,6 +169,31 @@ def _phase_timing(timings: dict, phase: str):; symbols: _phase_timing, _skip_unsupported_lamport_placement, _Nvfp4Target, deployments

```diff
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py
@@ -2,18 +2,26 @@
+import ctypes
+import pickle
+from contextlib import nullcontext
+__extra_import_path__ = ["~/tests/integration"]
-from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import _lamport
+from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport_topology.py
@@ -0,0 +1,120 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Cross-host peer memory requirements of the Mistral Large 4 Lamport kernels."""
+import ctypes
+import socket
+import pynvml
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py
@@ -32,6 +32,7 @@
```

### PR #23901 - [https://nvbugs/7219416][fix] Stream Mistral Large 4 checkpoint shard reads across node-local ranks

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23901
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weight_table.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py`; associated commits `09c970d1cfa5`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +543/-46, 653 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py` modified +339/-0 (339 lines); hunks: -25,6 +25,8; -1078,6 +1080,343 @@ def test_tiny_load_streams_from_the_shard_files(world, r...; symbols: test_tiny_load_streams_from_the_shard_files, test_local_shard_comm_selection_and_fallbacks, _get_comm, test_warm_shard_stripes_cover_file_without_overlap
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weight_table.py` modified +204/-45 (249 lines); hunks: -353,12 +353,108 @@ def _shard_files(core, weights) -> tuple[Path, dict[str,...; -368,7 +464,10 @@ def _drop_page_cache(path: Path) -> None:; symbols: _shard_files, _local_shard_comm, _warm_shard_stripe, _warm_shard

```diff
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py
@@ -25,6 +25,8 @@
+import os
+import threading
@@ -1078,6 +1080,343 @@ def test_tiny_load_streams_from_the_shard_files(world, rank, tmp_path, monkeypat
+def test_local_shard_comm_selection_and_fallbacks(monkeypatch):
+    """`_local_shard_comm` returns the node-local MPI communicator only when multi-rank MPI
+    matches the model mapping and the local communicator spans more than one rank."""
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weight_table.py
@@ -353,12 +353,108 @@ def _shard_files(core, weights) -> tuple[Path, dict[str, str]] | None:
+_WARM_CHUNK_BYTES = 64 << 20
+_WARM_STRIPE_ALIGN = 1 << 20
+def _local_shard_comm(core):
+    """Node-local MPI communicator shared by ranks loading together, or None when uncoordinated."""
+    mapping = getattr(getattr(core, "model_config", None), "mapping", None)
+    if mapping is None or mapping.world_size <= 1:
```

### PR #23630 - [None][test] Enable Pyrefly missing-attribute checks in tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23630
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`; associated commits `be0ef84367a5`
- Generated inventory (not a manual audit): GitHub files API, 479 files, +3945/-2004, 19216 patch lines available.

- `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +3/-0 (3 lines); hunks: -16,6 +16,8; -190,6 +192,7 @@ def test_mistral_large4_disagg(tmp_path: Path, capfd: pytest...; symbols: test_mistral_large4_disagg
- `tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py` modified +3/-0 (3 lines); hunks: -23,6 +23,9 @@ class ConsumableWeightsDict:; symbols: ConsumableWeightsDict, __init__
- `tensorrt_llm/_torch/pyexecutor/py_executor.py` modified +85/-58 (143 lines); hunks: -19,7 +19,7; -58,6 +58,7; symbols: PyExecutor, _initialize_execution, on_detected, _maybe_record_hang_diagnostic_phase
- `tensorrt_llm/executor/zmq_wire/codec.py` modified +66/-55 (121 lines); hunks: -124,7 +124,7 @@ def put_blob(; -135,10 +135,10 @@ def get_blob(; symbols: put_blob, get_blob, track_shm
- `tensorrt_llm/llmapi/llm.py` modified +68/-9 (77 lines); hunks: -24,7 +24,7; -35,7 +35,8; symbols: RequestOutput, __init__, BaseLLM, _validate_prepared_media
- `tensorrt_llm/contracts/engine/v1/wire_codec.py` modified +42/-28 (70 lines); hunks: -148,11 +148,22 @@ class FrameRow:; -165,7 +176,7 @@ def encode_frame(; symbols: FrameRow, parsed_extra, encode_frame, _encode_frame_python
- `tensorrt_llm/_torch/utils.py` modified +36/-25 (61 lines); hunks: -8,7 +8,7; -23,30 +23,41; symbols: AuxStreamType, EventType, is_gdn_replay_enabled
- `tensorrt_llm/_torch/distributed/communicator.py` modified +35/-7 (42 lines); hunks: -22,7 +22,8; -59,6 +60,9; symbols: reduce_op_to_mpi, Distributed, recv_object, isend_object

```diff
diff -- tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py
@@ -16,6 +16,8 @@
+from tensorrt_llm.llmapi.mpi_session import RemoteMpiCommSessionClient
@@ -190,6 +192,7 @@ def test_mistral_large4_disagg(tmp_path: Path, capfd: pytest.CaptureFixture[str]
+    assert isinstance(session, RemoteMpiCommSessionClient)
diff -- tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py
@@ -23,6 +23,9 @@ class ConsumableWeightsDict:
+    checkpoint_dir: str | None = None
+    checkpoint_prefix: str = ""
diff -- tensorrt_llm/_torch/pyexecutor/py_executor.py
@@ -19,7 +19,7 @@
-                    cast)
+                    cast, overload)
@@ -58,6 +58,7 @@
+                                          DSparkDecodingConfig,
@@ -121,7 +122,8 @@
-from .cuda_graph_runner import ADPShapeAgreement, CUDAGraphRunner
diff -- tensorrt_llm/executor/zmq_wire/codec.py
```

### PR #24000 - [https://nvbugs/7244940][fix] [https://nvbugs/7244933] Check cross-host peer memory before DeepSeek-V4.1 startup

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24000
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport_topology.py`, `tests/integration/defs/accuracy/modeling_v2/mistral_large4/_common.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py`; associated commits `7678eda0ecef`
- Generated inventory (not a manual audit): GitHub files API, 16 files, +478/-99, 892 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py` modified +66/-14 (80 lines); hunks: -18,6 +18,7; -294,7 +295,8 @@ def test_cross_host_lamport_requires_shared_fabric(; symbols: test_cross_host_lamport_requires_shared_fabric, all_gather, fabric_info, test_probe_worker_lamport_placement_uses_installed_module_and_rank_ordinal
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport_topology.py` modified +7/-23 (30 lines); hunks: -3,14 +3,14; -59,10 +59,11 @@ def _gather(value, world: int) -> list:; symbols: _gather, check_lamport_topology, probe_worker_lamport_placement
- `tests/integration/defs/accuracy/modeling_v2/mistral_large4/_common.py` modified +2/-26 (28 lines); hunks: -52,6 +52,7; -169,31 +170,6 @@ def _phase_timing(timings: dict, phase: str):; symbols: _phase_timing, _skip_unsupported_lamport_placement, _Nvfp4Target, serving
- `tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py` modified +8/-15 (23 lines); hunks: -62,6 +62,7; -85,7 +86,12 @@ class _DeepseekV41Gate(LlmapiAccuracyTestHarness):; symbols: _DeepseekV41Gate, _llm, _gsm8k

```diff
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py
@@ -18,6 +18,7 @@
+from tensorrt_llm._torch.distributed import peer_buffers
@@ -294,7 +295,8 @@ def test_cross_host_lamport_requires_shared_fabric(
-    monkeypatch.setattr(socket, "gethostname", lambda: "tray-a")
+    monkeypatch.setattr(peer_buffers, "peer_host_info", lambda: ("tray-a", "host-a"))
+    monkeypatch.setattr(dist, "get_rank", lambda: 0)
@@ -315,8 +317,8 @@ def test_cross_host_lamport_requires_shared_fabric(
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport_topology.py
@@ -3,14 +3,14 @@
-import socket
+from tensorrt_llm._torch.distributed import peer_buffers
@@ -59,10 +59,11 @@ def _gather(value, world: int) -> list:
-    host = socket.gethostname()
-    hosts = _gather(host, world)
-    if len(set(hosts)) == 1:
diff -- tests/integration/defs/accuracy/modeling_v2/mistral_large4/_common.py
@@ -52,6 +52,7 @@
```

### PR #23636 - [https://nvbugs/7201579][fix] Use fresh OS-assigned TCPStore for MPI Lamport and DeepGEMM process-group rendezvous

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23636
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/comm/cute_dsl_allreduce_add_rmsnorm.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py`; associated commits `65aa5f11d849`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +1104/-287, 1591 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py` modified +61/-27 (88 lines); hunks: -14,9 +14,11; -37,44 +39,59 @@ def process_group(monkeypatch):; symbols: process_group, _mpi_comm, test_mpi_root_broadcasts_routable_address_for_loopback_hostname, test_mpi_root_broadcasts_routable_address_via_get_local_ip
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py` modified +4/-43 (47 lines); hunks: -25,7 +25,6; -67,50 +66,12 @@ def ensure_process_group(rank: int, world: int) -> None:; symbols: ensure_process_group
- `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/comm/_lamport.py` modified +3/-41 (44 lines); hunks: -110,49 +110,11 @@ def ensure_process_group(rank: int, world: int) -> None:; symbols: ensure_process_group
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/comm/cute_dsl_allreduce_add_rmsnorm.py` modified +15/-12 (27 lines); hunks: -231,18 +231,21 @@ class CuteDslAllreduceAddRmsnorm(OpWrapper):; symbols: CuteDslAllreduceAddRmsnorm

```diff
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/comm/test_modeling_v2_lamport_process_group.py
@@ -14,9 +14,11 @@
+from torch.distributed.constants import default_pg_timeout
+import tensorrt_llm._utils as utils
@@ -37,44 +39,59 @@ def process_group(monkeypatch):
-def _mpi_comm(monkeypatch, rank, address=None):
+def _mpi_comm(monkeypatch, rank, address=None, size=8):
-    comm.Get_size.return_value = 8
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py
@@ -25,7 +25,6 @@
-import os
@@ -67,50 +66,12 @@ def ensure_process_group(rank: int, world: int) -> None:
-    be none. Three cases, in order:
-    * A group is already up (the engine brought one up, or a test launcher
-      did): it has to be this rank in a group of `world`, and is used as is.
-    * The rendezvous address is in the environment (`MASTER_ADDR`,
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/comm/_lamport.py
@@ -110,49 +110,11 @@ def ensure_process_group(rank: int, world: int) -> None:
```

### PR #24024 - [None][test] Move Kimi K3 kernel tests and Mistral Large 4 FP8 sweeps to post-merge

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24024
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/gemm/test_modeling_v2_fp8_prequantized_swap_ab_gemm.py`; associated commits `bd6b3ab65096`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +68/-36, 235 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/gemm/test_modeling_v2_fp8_prequantized_swap_ab_gemm.py` modified +17/-6 (23 lines); hunks: -8,6 +8,10; -282,12 +286,19 @@ def _points(spec, seed: int) -> None:; symbols: _points, _cell_params

```diff
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/gemm/test_modeling_v2_fp8_prequantized_swap_ab_gemm.py
@@ -8,6 +8,10 @@
+    EVERY_M_TO,
+    MAX_NUM_TOKENS,
+)
+from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (
@@ -282,12 +286,19 @@ def _points(spec, seed: int) -> None:
-def _cell_params():
```

### PR #23773 - [None][test] Route Modeling V2 large op cells to post-merge via post_merge marker

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23773
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/activation/tanh_softcap.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/activation/test_modeling_v2_tanh_softcap.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_cute_dsl_ds_mla_sparse_decode.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_cute_dsl_fp8_paged_mqa_logits.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_cute_dsl_indexer_k_cache_update.py` and 12 files; associated commits `9dd6fd38251e`
- Generated inventory (not a manual audit): GitHub files API, 24 files, +148/-70, 433 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_cute_dsl_ds_mla_sparse_decode.py` modified +5/-2 (7 lines); hunks: -253,7 +253,10 @@ def _run_1m(spec, seed) -> None:; -550,7 +553,7 @@ def test_global_split_concurrent_graph_workspaces(heads: int...; symbols: _run_1m, test_certified_cells, test_global_split_concurrent_graph_workspaces, test_global_split_at_1m_large_address
- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_flash_mla_sparse_prefill.py` modified +3/-1 (4 lines); hunks: -349,7 +349,9 @@ def _run_ws(spec, seed) -> None:; symbols: _run_ws
- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/activation/test_modeling_v2_tanh_softcap.py` modified +2/-1 (3 lines); hunks: -77,7 +77,8 @@ def _compare(out: torch.Tensor, ref: torch.Tensor) -> float:; symbols: _compare, _cell_params
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/activation/tanh_softcap.py` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ class TanhSoftcap(OpWrapper):; symbols: TanhSoftcap
- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_cute_dsl_fp8_paged_mqa_logits.py` modified +1/-1 (2 lines); hunks: -459,7 +459,7 @@ def _cell_ids(cells) -> list:; symbols: _cell_ids, test_certified_cells
- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_cute_dsl_indexer_k_cache_update.py` modified +1/-1 (2 lines); hunks: -702,7 +702,7 @@ def _cell_ids(cells) -> list[str]:; symbols: _cell_ids, test_certified_cells
- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_ds_mla_dequant_gather.py` modified +1/-1 (2 lines); hunks: -127,7 +127,7 @@ def _check_prefixes(args, full: torch.Tensor) -> int:; symbols: _check_prefixes
- `tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_ds_mla_rope_append.py` modified +1/-1 (2 lines); hunks: -475,7 +475,7 @@ def _run_1m(spec, seed: int) -> None:; symbols: _run_1m, test_certified_cells

```diff
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_cute_dsl_ds_mla_sparse_decode.py
@@ -253,7 +253,10 @@ def _run_1m(spec, seed) -> None:
-    [pytest.param(c, marks=[pytest.mark.large] if c.spec.get("large") else []) for c in op.CELLS],
+    [
+        pytest.param(c, marks=[pytest.mark.post_merge] if c.spec.get("large") else [])
+        for c in op.CELLS
+    ],
@@ -550,7 +553,7 @@ def test_global_split_concurrent_graph_workspaces(heads: int, use_wrapper: bool)
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/test_modeling_v2_flash_mla_sparse_prefill.py
@@ -349,7 +349,9 @@ def _run_ws(spec, seed) -> None:
-        pytest.param(c, id=c.why[:60], marks=[pytest.mark.large] if c.spec.get("large") else [])
+        pytest.param(
+            c, id=c.why[:60], marks=[pytest.mark.post_merge] if c.spec.get("large") else []
+        )
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/activation/test_modeling_v2_tanh_softcap.py
@@ -77,7 +77,8 @@ def _compare(out: torch.Tensor, ref: torch.Tensor) -> float:
-        pytest.param(c, marks=pytest.mark.large) if c.spec.get("large") else c for c in op.CELLS
+        pytest.param(c, marks=pytest.mark.post_merge) if c.spec.get("large") else c
```

### PR #24021 - [TRTLLM-18345][test] Stress Mistral Large 4 across two GB300 nodes

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24021
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/stress_test/disaggregated/configs/mistral_large4_1p1d_tep4.yaml`; associated commits `eabee821b3cb`
- Generated inventory (not a manual audit): GitHub files API, 8 files, +238/-29, 446 patch lines available.

- `tests/integration/defs/stress_test/disaggregated/configs/mistral_large4_1p1d_tep4.yaml` added +77/-0 (77 lines); hunks: -0,0 +1,77

```diff
diff -- tests/integration/defs/stress_test/disaggregated/configs/mistral_large4_1p1d_tep4.yaml
@@ -0,0 +1,77 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# From tests/integration/defs with LLM_MODELS_ROOT set on two GB300 nodes:
+# srun --kill-on-bad-exit=1 --nodes=2 --ntasks-per-node=1 --gpus-per-node=4 \
+#   python -m pytest stress_test/disaggregated/test_multinode.py::test_mistral_large4_1p1d_tep4 \
+#   --output-dir=/path/to/results -sv
```

### PR #23934 - [TRTLLM-17266][refactor] Register tool and reasoning parsers with shared NameRegistry and add DeepSeek-V3.1 / MiniMax-M2 auto coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23934
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/llmapi/reasoning/mistral_large_4.py`, `tensorrt_llm/serve/extensions/mistral_large_4.py`, `tensorrt_llm/serve/parsers/tool/mistral_large_4_parser.py`, `tensorrt_llm/serve/tool_parser/mistral_large_4_parser.py`, `tests/integration/defs/accuracy/modeling_v2/mistral_large4/multimodal.py` and 6 files; associated commits `7f4a8c18431e`
- Generated inventory (not a manual audit): GitHub files API, 137 files, +12170/-8599, 22610 patch lines available.

- `tensorrt_llm/serve/tool_parser/mistral_large_4_parser.py` modified +15/-275 (290 lines); hunks: -1,281 +1,21; symbols: _Arguments, __init__, feed, ready
- `tensorrt_llm/llmapi/reasoning/mistral_large_4.py` modified +17/-7 (24 lines); hunks: -16,15 +16,11; -122,3 +118,17 @@ def _emit(self, text: str, content: list[str], reasoning: l...; symbols: MistralLarge4ReasoningParser, _emit, structured_output_format
- `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_parsers.py` modified +4/-6 (10 lines); hunks: -19,24 +19,22
- `tests/integration/defs/accuracy/modeling_v2/mistral_large4/multimodal.py` modified +0/-0 (0 lines)
- `tensorrt_llm/serve/parsers/tool/mistral_large_4_parser.py` added +283/-0 (283 lines); hunks: -0,0 +1,283; symbols: _Arguments, __init__, feed, ready
- `tensorrt_llm/serve/extensions/mistral_large_4.py` modified +2/-18 (20 lines); hunks: -19,7 +19,7; -50,9 +50,7 @@ def native_tool_guided_decoding(request, tokenizer):; symbols: native_tool_guided_decoding, MistralLarge4ServingExtension, forced_tool_call_decoding, structured_output_format

```diff
diff -- tensorrt_llm/serve/tool_parser/mistral_large_4_parser.py
@@ -1,281 +1,21 @@
-"""Tool-call parser for Mistral-Large-4 output.
+"""Compatibility shim for tensorrt_llm.serve.parsers.tool.mistral_large_4_parser. Add new code there."""
-Mistral-Large-4 (mistral-common Tekken v15) writes a call as the control tokens
-``[TOOL_CALLS]`` and ``[ARGS]`` around the function name, followed by the JSON arguments.
-Parallel calls repeat the block, and nothing closes the last one but the end of sequence::
+import warnings
diff -- tensorrt_llm/llmapi/reasoning/mistral_large_4.py
@@ -16,15 +16,11 @@
-from tensorrt_llm.llmapi.reasoning_parser import (
-    BaseReasoningParser,
-    ReasoningParserResult,
-    _trailing_partial_marker,
-    register_reasoning_parser,
-)
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_parsers.py
@@ -19,24 +19,22 @@
```

### PR #23378 - [None][perf] Mistral Large 4 SM107: Modeling V2 DEP/TEP/TP optimizations, native ISS csrc, and tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23378
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/common.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/deployment.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/draft.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/__init__.py` and 167 files; associated commits `a0e0e8be6bdd`
- Generated inventory (not a manual audit): GitHub files API, 186 files, +32461/-6056, 30665 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/moe/_ml4_moe_dsl.py` added +3754/-0 (3754 lines)
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` modified +1716/-649 (2365 lines)
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` modified +1296/-912 (2208 lines)
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/csrc/ml4DsaHistTopK.cu` added +1971/-0 (1971 lines); hunks: -0,0 +1,1971
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` modified +806/-910 (1716 lines)
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/gemm/_ml4_ix_q_fused_dsl.py` added +1551/-0 (1551 lines); hunks: -0,0 +1,1551; symbols: _acc_cols, _a_col0, tmem_cols, build_dsl
- `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_check_deployment.py` added +1334/-0 (1334 lines); hunks: -0,0 +1,1334; symbols: _core_cls, _mapping, _model_cfg, _llm_args
- `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/gemm/_ml4_mx_gemv_dsl.py` added +1321/-0 (1321 lines); hunks: -0,0 +1,1321; symbols: num_k_tiles, acc_cols, a_col0, tmem_cols

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/csrc/ml4DsaHistTopK.cu
@@ -0,0 +1,1971 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/kernels/gemm/_ml4_ix_q_fused_dsl.py
@@ -0,0 +1,1551 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# FORKED_FROM: tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/gemm/m3_mx_gemv_kernel.py@384ad7fa1c
+"""CuTe DSL kernel for single-launch fused Indexer Q (LayerNorm + ix_wq_b + SSMax + RoPE + FP8)."""
+from __future__ import annotations
+HEADS = 32
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/test_check_deployment.py
@@ -0,0 +1,1334 @@
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
