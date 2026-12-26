# TensorRT-LLM GLM-5 Series Model PR Optimization History

## 2026-12-26 · Why GLM-5.2 skips the four-B300 target in deterministic mode

[PR #24355](https://github.com/NVIDIA/TensorRT-LLM/pull/24355) merged on 2026-12-21 at 07:11:37 UTC.
Reviewed the complete 29-line diff at `227bb83c38f98e5a0ec351fe2b4f942b334c935e` (2 files, +7/−0).

On four B300s, the GLM-5.2 NVFP4 TEP4 target splits attention across four ranks and shards the experts four ways.
Its [fused FC2 epilogue](https://github.com/NVIDIA/TensorRT-LLM/blob/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f/tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_grouped_gemm_finalize_fusion.py#L37-L45) adds several experts’ contributions to the same token row with BF16 atomics.
The order can vary between runs, changing the rounding.

[ModelConfig](https://github.com/NVIDIA/TensorRT-LLM/blob/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f/tensorrt_llm/_torch/model_config.py#L768-L772) sets `moe_disable_finalize_fusion` when either `FORCE_DETERMINISTIC=1` or `FORCE_MOE_KERNEL_DETERMINISTIC=1`.
After the checkpoint checks pass, [routing.py](https://github.com/NVIDIA/TensorRT-LLM/blob/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f/tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py#L412-L437) (+5/−0) now raises `NoTarget` if that flag is set.
The [resolver](https://github.com/NVIDIA/TensorRT-LLM/blob/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f/tensorrt_llm/_torch/modeling_v2/_router_index.py#L601-L643) returns `None` in `auto` so the engine uses the built-in model. In `require` it raises `ValueError`.

The [CPU regression test](https://github.com/NVIDIA/TensorRT-LLM/blob/227bb83c38f98e5a0ec351fe2b4f942b334c935e/tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py#L981-L1019) (+2/−0) starts with one `full` indexer followed by 77 `shared` layers.
That configuration selects TEP4. Flipping just the fusion flag makes `auto` decline it.

**Local check.** Ran the extracted routing logic on CPU with SM103, FP8 KV, no speculation and stubbed device, checkpoint metadata and target classes.
With either switch set alone, the parent selected TEP4 in both modes. The merge and `84054dc4` returned `None` in `auto` and raised `ValueError` in `require`.
With both switches unset, all three revisions selected TEP4 in both modes. This checks target selection only. No GPU kernels ran.

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/source/blogs/media/tech_blog34_glm53_pareto.svg` | no retained PR matched this path |
| `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` | [#11990](https://github.com/NVIDIA/TensorRT-LLM/pull/11990), [#13901](https://github.com/NVIDIA/TensorRT-LLM/pull/13901), [#18388](https://github.com/NVIDIA/TensorRT-LLM/pull/18388) |
| `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md` | [#19136](https://github.com/NVIDIA/TensorRT-LLM/pull/19136), [#20454](https://github.com/NVIDIA/TensorRT-LLM/pull/20454), [#20755](https://github.com/NVIDIA/TensorRT-LLM/pull/20755) |
| `tensorrt_llm/_torch/configs/glm5_next.py` | [#19136](https://github.com/NVIDIA/TensorRT-LLM/pull/19136) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/csrc/CMakeLists.txt` | [#21019](https://github.com/NVIDIA/TensorRT-LLM/pull/21019), [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/README.md` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/checkpoint.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/decodeMoe.cu` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/decodeMoe.h` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/glm53Fp8Ops.cpp` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/mhcArBoundary.cu` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/mhcArBoundary.h` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/dims.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/fake_ops.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/ffn.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/kda.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/mhc.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/mla.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/streams.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/activation/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/activation/silu_and_mul.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/compact_sparse_rows.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/head_major.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/indexer_topk.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/kpool_expand.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/kpool_score.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/kpool_score_fp8.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/kpool_select.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/kpool_update.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/latent_values.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/mla_context_prologue.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/mla_prologue.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/sparse_mla_decode.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/comm/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/comm/mhc_ar_boundary.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/gemm/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/gemm/dsv3_router_gemm.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/gemm/fp8_blockwise_gemm.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/gemm/low_m_bf16_gemm.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/mhc/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/mhc/mhc_big_fuse.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/mhc/mhc_fused_hc.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/mhc/mhc_gemm_sqrsum.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/mhc/mhc_post_mapping.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/decode_moe.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/fp8_block_scale_moe_runner.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/grouped_blockwise_gemm.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/prefill_moe.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/norm/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/norm/rms_norm_gated_token_major.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/quantization/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/quantization/fp8_quantize_1x128.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/ssm/__init__.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/ssm/kda_decode.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/ssm/kda_mtp_decode.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/ssm/kda_prefill.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/ssm/kda_prefill_conv.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/ssm/reset_recurrent_state_rows.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082), [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/schedule.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/weights.py` | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/modeling.py` | [#22088](https://github.com/NVIDIA/TensorRT-LLM/pull/22088) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/weights.py` | [#22088](https://github.com/NVIDIA/TensorRT-LLM/pull/22088) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/modeling.py` | [#22088](https://github.com/NVIDIA/TensorRT-LLM/pull/22088) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/weights.py` | [#22088](https://github.com/NVIDIA/TensorRT-LLM/pull/22088) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/__init__.py` | [#21019](https://github.com/NVIDIA/TensorRT-LLM/pull/21019) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/comm.py` | [#21019](https://github.com/NVIDIA/TensorRT-LLM/pull/21019) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/bindings.cpp` | [#21019](https://github.com/NVIDIA/TensorRT-LLM/pull/21019) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/common.h` | [#21019](https://github.com/NVIDIA/TensorRT-LLM/pull/21019) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/gemm.cpp` | [#21019](https://github.com/NVIDIA/TensorRT-LLM/pull/21019) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/gemm.h` | [#21019](https://github.com/NVIDIA/TensorRT-LLM/pull/21019) |
| `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/allreduce.cu` | [#21019](https://github.com/NVIDIA/TensorRT-LLM/pull/21019) |
| ... | 894 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f) on 2026-12-26
- Git-traced PRs: 43
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 43
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-03-18 | [#11990](https://github.com/NVIDIA/TensorRT-LLM/pull/11990) | merged | [None][feat] GLM 5 support and DSA MTP fixes | `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md`, `tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py`, `tensorrt_llm/_torch/models/modeling_deepseekv3.py` |
| 2026-05-11 | [#13901](https://github.com/NVIDIA/TensorRT-LLM/pull/13901) | merged | [None][chore] Remove glm_moe_dsa tokenizer WAR after Transformers 5.x upgrade | `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md`, `tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py`, `tensorrt_llm/tokenizer/glm_moe_dsa/__init__.py` |
| 2026-06-11 | [#14960](https://github.com/NVIDIA/TensorRT-LLM/pull/14960) | merged | [None][test] Update K2.5 andGLM-5 into CI Perf Test | `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_8k1k_con1024_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_glm-5-fp4_1k1k_con4096_ctx1_dep2_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` |
| 2026-07-23 | [#16524](https://github.com/NVIDIA/TensorRT-LLM/pull/16524) | merged | [None][feat] Default GLM-5 to the Python KV-cache transceiver | `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp4ep4_gentp4ep4_glm5_nvfp4_dp_tllm.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` |
| 2026-08-21 | [#18006](https://github.com/NVIDIA/TensorRT-LLM/pull/18006) | merged | [https://nvbugs/6329155][fix] Raise glm5 tep8 8k1k max_num_tokens to 8192 to fit isl=8192 prefill | `tests/scripts/perf-sanity/aggregated/glm5_fp4_blackwell.yaml` |
| 2026-08-31 | [#18388](https://github.com/NVIDIA/TensorRT-LLM/pull/18388) | merged | [None][doc] Update GLM-5 docs for GLM-5.3 and disaggregated serving | `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` |
| 2026-09-04 | [#18470](https://github.com/NVIDIA/TensorRT-LLM/pull/18470) | merged | [None][test] validate GLM-5.2 feature support matrix | `tests/integration/defs/accuracy/test_glm52.py` |
| 2026-09-28 | [#19136](https://github.com/NVIDIA/TensorRT-LLM/pull/19136) | merged | [None][feat] Add GLM-5.3-Flash (glm5_next) support | `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py`, `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py` |
| 2026-10-14 | [#20127](https://github.com/NVIDIA/TensorRT-LLM/pull/20127) | merged | [None][feat] Support NVFP4 GLM-5.3-Flash checkpoints | `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` |
| 2026-10-15 | [#20251](https://github.com/NVIDIA/TensorRT-LLM/pull/20251) | merged | [None][perf] Score only visible pools on BF16 tensor cores in the GLM-5.3-Flash indexer | `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` |
| 2026-10-20 | [#20547](https://github.com/NVIDIA/TensorRT-LLM/pull/20547) | merged | [None][fix] Pass every expert's input_scale to the glm5_next NVFP4 MoE loader | `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` |
| 2026-10-20 | [#20389](https://github.com/NVIDIA/TensorRT-LLM/pull/20389) | merged | [None][perf] GLM-5.3-Flash: share KDA verify offsets, fuse mHC in every phase, BF16 router GEMM | `tensorrt_llm/_torch/models/modeling_glm5_next.py` |
| 2026-10-21 | [#20454](https://github.com/NVIDIA/TensorRT-LLM/pull/20454) | merged | [TRTLLM-16480][perf] Speed up GLM-5.3-Flash sparse attention | `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md` |
| 2026-10-22 | [#20742](https://github.com/NVIDIA/TensorRT-LLM/pull/20742) | merged | [None][fix] Keep GLM-5.3-Flash MTP draft layers in the target KV cache | `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`, `tensorrt_llm/_torch/speculative/utils.py` |
| 2026-10-22 | [#20680](https://github.com/NVIDIA/TensorRT-LLM/pull/20680) | merged | [None][test] Add Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash and GLM-5.3-Flash perf-sanity cases; reset perf-sanity timeouts | `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` |
| 2026-10-24 | [#20517](https://github.com/NVIDIA/TensorRT-LLM/pull/20517) | merged | [None][feat] Staircase: GLM-5.2 NVFP4 low-latency decode target for Rubin (modeling_v2, TP16) | `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/modeling.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/_model.py` |
| 2026-10-28 | [#21080](https://github.com/NVIDIA/TensorRT-LLM/pull/21080) | merged | [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases | `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_glm53-flash-fp8_8k1k_con16_ctx1_tep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` |
| 2026-10-28 | [#20755](https://github.com/NVIDIA/TensorRT-LLM/pull/20755) | merged | [None][perf] Speed up GLM-5.3-Flash serving on Blackwell | `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` |
| 2026-10-29 | [#20662](https://github.com/NVIDIA/TensorRT-LLM/pull/20662) | merged | [TRTLLM-16980][feat] modeling_v2: GLM-5.2-NVFP4 sm_103 tep4 target | `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_append_paged_kv_assign_q.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_generation.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/comm/_cute_dsl_allreduce_op_matrix.py` |
| 2026-11-03 | [#20639](https://github.com/NVIDIA/TensorRT-LLM/pull/20639) | merged | [None][feat] Run GLM-5.3-Flash sparse attention on SM120 through FlashInfer | `tests/integration/defs/accuracy/test_glm53_flash.py`, `tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/kernels.py` |
| 2026-11-04 | [#21500](https://github.com/NVIDIA/TensorRT-LLM/pull/21500) | merged | [None][test] Add coverage for Glm5NextForConditionalGeneration | `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` |
| 2026-11-10 | [#21832](https://github.com/NVIDIA/TensorRT-LLM/pull/21832) | merged | [None][test] Remove GLM-5, Qwen3 and DSV4-Pro gen_only perf-sanity cases; add MiniMax-M3, Kimi-K3 and GLM-5.3-Flash cases | `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` |
| 2026-11-11 | [#21787](https://github.com/NVIDIA/TensorRT-LLM/pull/21787) | merged | [None][feat] Add Modeling V2 GLM-5.3-Flash NVFP4 targets on SM100 with fused MTP-Eagle | `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/spec/test_modeling_v2_mtp_step.py`, `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/__init__.py` |
| 2026-11-11 | [#22032](https://github.com/NVIDIA/TensorRT-LLM/pull/22032) | merged | [https://nvbugs/7024242][fix] Scope the GLM-5.2 sm_103 tp8 accuracy engine's environment overrides | `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/test_accuracy.py` |
| 2026-11-12 | [#21695](https://github.com/NVIDIA/TensorRT-LLM/pull/21695) | merged | [None][perf] modeling_v2 GLM-5.2 NVFP4 sm_103 tep4: faster prefill and decode, MTP3 / MTP5, long-context decode | `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_wide_decode_routing.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_wide_decode_capture.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_acc_padded.py` |
| 2026-11-15 | [#21585](https://github.com/NVIDIA/TensorRT-LLM/pull/21585) | merged | [None][feat] StairCase: GLM-5.2 NVFP4 Rubin high-throughput target | `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/__init__.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/__init__.py` |
| 2026-11-17 | [#21179](https://github.com/NVIDIA/TensorRT-LLM/pull/21179) | merged | [None][perf] GLM-5.3-Flash FP8 performance fixes on Hopper | `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` |
| 2026-11-18 | [#22088](https://github.com/NVIDIA/TensorRT-LLM/pull/22088) | merged | [None][fix] Tighten GLM-5.3-Flash modeling_v2 routing and fused MTP step | `tests/unittest/_torch/modeling_v2/models/glm5_next/_glm5_next_generic_calls.py`, `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_generic_calls_audit.py`, `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/test_glm53_flash_default_text_only.py` |
| 2026-11-18 | [#22082](https://github.com/NVIDIA/TensorRT-LLM/pull/22082) | merged | [None][feat] ModelingV2: GLM-5.3-Flash block-FP8 target for sm_10x tp4 | `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/grouped_blockwise_gemm.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/decodeMoe.cu`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py` |
| 2026-11-19 | [#22621](https://github.com/NVIDIA/TensorRT-LLM/pull/22621) | merged | [None][feat] Run the GLM-5.3-Flash FP8 Modeling V2 target on sm_103 | `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/README.md`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/routing.py`, `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py` |
| 2026-11-20 | [#21019](https://github.com/NVIDIA/TensorRT-LLM/pull/21019) | merged | [None][feat] ModelingV2: GLM-5.3-Flash-NVFP4 on sm_10x (B200, GB300), tp4 with MTP | `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/elementwise.cu`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/mla.cu`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/moe_fp4.cu` |
| 2026-11-20 | [#22651](https://github.com/NVIDIA/TensorRT-LLM/pull/22651) | merged | [None][feat] modeling_v2: route GLM-5.3-NVFP4 to the sm103 TP8 low-latency target | `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/README.md` |
| 2026-11-23 | [#21847](https://github.com/NVIDIA/TensorRT-LLM/pull/21847) | merged | [None][fix] Acquire the GLM-5.2 routed MoE FC1 operand barriers at cluster scope | `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/test_modeling_v2_cute_dsl_routed_moe_xc_sync.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/kernel_xc.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/ptx.py` |
| 2026-11-24 | [#22712](https://github.com/NVIDIA/TensorRT-LLM/pull/22712) | merged | [None][fix] Acquire cluster-scope routing barriers in the GLM-5.2 TEP4 fused top-k routing kernels | `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_decode_topk_routing_rep.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide.py` |
| 2026-11-25 | [#22787](https://github.com/NVIDIA/TensorRT-LLM/pull/22787) | merged | [https://nvbugs/7135756][fix] Raise the GLM-5.2 TEP4 MTP1 GSM8K difference limit from 1.2 to 2.0 | `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_accuracy.py` |
| 2026-11-29 | [#21845](https://github.com/NVIDIA/TensorRT-LLM/pull/21845) | merged | [None][fix] Fix TMEM release ordering and cluster-scope mailbox waits in GLM-5.2 SM107 low-M split-K GEMMs | `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/gemm/test_modeling_v2_cute_dsl_low_m_splitk_sync.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk_fused.py` |
| 2026-11-30 | [#21846](https://github.com/NVIDIA/TensorRT-LLM/pull/21846) | merged | [None][fix] Fix TMEM release ordering and cluster-scope mailbox waits in GLM-5.2 TEP4 kernels | `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/gemm/test_modeling_v2_cute_dsl_tgv_gemm_sync.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/moe/test_modeling_v2_cute_dsl_moe_prefill_gg1_sync.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/tgv_gemm_dsl.py` |
| 2026-11-30 | [#22713](https://github.com/NVIDIA/TensorRT-LLM/pull/22713) | merged | [None][fix] Acquire the cluster-scope split-K mailbox barrier in the GLM-5.2 TEP4 MXF8 projection GEMM | `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_mxf8_template.py` |
| 2026-12-07 | [#23370](https://github.com/NVIDIA/TensorRT-LLM/pull/23370) | merged | [None][test] Add GLM-5.3-Flash NVFP4 AgentX and FP8 ModelingV2 GB300 perf-sanity cases | `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_nvfp4_agentx_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` |
| 2026-12-10 | [#22499](https://github.com/NVIDIA/TensorRT-LLM/pull/22499) | merged | [TRTLLM-14889][feat] Qualify GLM-5 (DSA + FP8 block-scale MoE) on SM90 for MX | `tests/unittest/_torch/pyexecutor/test_model_loader_mx_glm5.py`, `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py`, `tensorrt_llm/_torch/weight_sharing/post_transform_profiles.py` |
| 2026-12-11 | [#23608](https://github.com/NVIDIA/TensorRT-LLM/pull/23608) | merged | [TRTLLM-18573][fix] Restore GLM-5.2 NVFP4 high-throughput warmup | `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/attention/backend.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/moe/megamoe.py` |
| 2026-12-15 | [#23479](https://github.com/NVIDIA/TensorRT-LLM/pull/23479) | merged | [None][feat] Support BF16 weight loading and allow_partial_loading in Glm5Next | `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` |
| 2026-12-21 | [#24355](https://github.com/NVIDIA/TensorRT-LLM/pull/24355) | merged | [#24354][fix] Respect FORCE_DETERMINISTIC when routing GLM-5.2 on B300 | `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` |

## Per-PR Diff Audit Cards

### PR #11990 - [None][feat] GLM 5 support and DSA MTP fixes

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11990
- Status/date: merged / 2026-03-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md`; associated commits `07e2440108ec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +868/-63, 1187 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` added +384/-0 (384 lines); hunks: -0,0 +1,384; `tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py` added +87/-0 (87 lines); hunks: -0,0 +1,87; symbols: _load_tokenizer_config, GlmMoeDsaTokenizer, __init__, from_pretrained, touching `_load_tokenizer_config, GlmMoeDsaTokenizer, __init__`; `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +6/-0 (6 lines); hunks: -1784,6 +1784,7 @@ def forward(; -1820,6 +1821,11 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: forward, DeepseekV3ForCausalLM, __init__, touching `forward, DeepseekV3ForCausalLM, __init__`; `tensorrt_llm/_torch/models/modeling_speculative.py` modified +3/-3 (6 lines); hunks: -786,7 +786,7 @@ def __init__(; -830,7 +830,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],; symbols: __init__, load_weights, touching `__init__, load_weights`.
- Code diff details:
  - `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` added +384/-0 (384 lines); hunks: -0,0 +1,384
  - `tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py` added +87/-0 (87 lines); hunks: -0,0 +1,87; symbols: _load_tokenizer_config, GlmMoeDsaTokenizer, __init__, from_pretrained
  - `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +6/-0 (6 lines); hunks: -1784,6 +1784,7 @@ def forward(; -1820,6 +1821,11 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: forward, DeepseekV3ForCausalLM, __init__
  - `tensorrt_llm/_torch/models/modeling_speculative.py` modified +3/-3 (6 lines); hunks: -786,7 +786,7 @@ def __init__(; -830,7 +830,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],; symbols: __init__, load_weights
  - `tensorrt_llm/tokenizer/glm_moe_dsa/__init__.py` added +5/-0 (5 lines); hunks: -0,0 +1,5
- Key code excerpts:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md
@@ -0,0 +1,384 @@
+# Deployment Guide for GLM-5 on TensorRT LLM - Blackwell Hardware
+## Introduction
+This deployment guide provides step-by-step instructions for running the GLM-5 model using TensorRT LLM with FP8 and NVFP4 quantization, optimized for NVIDIA Blackwell GPUs. It co
+GLM-5 uses Multi-Latent Attention (MLA) with DeepSeek Sparse Attention (DSA). It shares the same architecture as DeepSeek V3.2 and reuses the `DeepseekV32ForCausalLM` code path in
+The guide is intended for developers and practitioners seeking high-throughput or low-latency inference using NVIDIA's accelerated stack.
+## Prerequisites
diff -- tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py
@@ -0,0 +1,87 @@
+"""GLM-Moe-Dsa tokenizer implementation.
+Loads tokenizer from tokenizer.json and applies tokenizer_config.json manually
+to work around incompatibilities when the checkpoint was saved with
+transformers 5.x (TokenizersBackend / list-style extra_special_tokens).
+"""
+import json
diff -- tensorrt_llm/_torch/models/modeling_deepseekv3.py
@@ -1784,6 +1784,7 @@ def forward(
```

- Extracted files (not manually reviewed):
  - docs: `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` added +384/-0
  - runtime: `tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py` added +87/-0; `tensorrt_llm/_torch/models/modeling_deepseekv3.py` modified +6/-0; `tensorrt_llm/_torch/models/modeling_speculative.py` modified +3/-3; `tensorrt_llm/tokenizer/glm_moe_dsa/__init__.py` added +5/-0; `tensorrt_llm/_torch/attention_backend/sparse/dsa.py` modified +61/-37; `tensorrt_llm/_torch/speculative/interface.py` modified +83/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #13901 - [None][chore] Remove glm_moe_dsa tokenizer WAR after Transformers 5.x upgrade

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/13901
- Status/date: merged / 2026-05-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md`; associated commits `d68150c83771`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +6/-121, 206 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` modified +0/-6 (6 lines); hunks: -77,7 +77,6 @@ If you want to use the latest main branch, you can build from...; -99,7 +98,6 @@ GLM-5 natively supports Multi-Token Prediction (MTP), which en...; `tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py` removed +0/-98 (98 lines); hunks: -1,98 +0,0; symbols: _load_tokenizer_config, GlmMoeDsaTokenizer, __init__, vocab_size, touching `_load_tokenizer_config, GlmMoeDsaTokenizer, __init__`; `tensorrt_llm/tokenizer/glm_moe_dsa/__init__.py` removed +0/-5 (5 lines); hunks: -1,5 +0,0; `tensorrt_llm/tokenizer/tokenizer.py` modified +0/-1 (1 lines); hunks: -13,7 +13,6.
- Code diff details:
  - `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` modified +0/-6 (6 lines); hunks: -77,7 +77,6 @@ If you want to use the latest main branch, you can build from...; -99,7 +98,6 @@ GLM-5 natively supports Multi-Token Prediction (MTP), which en...
  - `tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py` removed +0/-98 (98 lines); hunks: -1,98 +0,0; symbols: _load_tokenizer_config, GlmMoeDsaTokenizer, __init__, vocab_size
  - `tensorrt_llm/tokenizer/glm_moe_dsa/__init__.py` removed +0/-5 (5 lines); hunks: -1,5 +0,0
  - `tensorrt_llm/tokenizer/tokenizer.py` modified +0/-1 (1 lines); hunks: -13,7 +13,6
  - `tensorrt_llm/bench/utils/data.py` modified +3/-3 (6 lines); hunks: -37,9 +37,9 @@ def initialize_tokenizer(model_name: str,; symbols: initialize_tokenizer
- Key code excerpts:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md
@@ -77,7 +77,6 @@ If you want to use the latest main branch, you can build from source: [https://n
-custom_tokenizer: glm_moe_dsa
@@ -99,7 +98,6 @@ GLM-5 natively supports Multi-Token Prediction (MTP), which enables speculative
-custom_tokenizer: glm_moe_dsa
@@ -156,10 +154,6 @@ trtllm-serve \
-#### `custom_tokenizer`
-* **Description:** Specifies a custom tokenizer to use. GLM-5 requires the `glm_moe_dsa` tokenizer.
diff -- tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py
@@ -1,98 +0,0 @@
-"""GLM-Moe-Dsa tokenizer implementation.
-Loads tokenizer from tokenizer.json and applies tokenizer_config.json manually
-to work around incompatibilities when the checkpoint was saved with
-transformers 5.x (TokenizersBackend / list-style extra_special_tokens).
-"""
-import json
diff -- tensorrt_llm/tokenizer/glm_moe_dsa/__init__.py
@@ -1,5 +0,0 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` modified +0/-6
  - runtime: `tensorrt_llm/tokenizer/glm_moe_dsa/tokenizer.py` removed +0/-98; `tensorrt_llm/tokenizer/glm_moe_dsa/__init__.py` removed +0/-5; `tensorrt_llm/tokenizer/tokenizer.py` modified +0/-1; `tensorrt_llm/bench/utils/data.py` modified +3/-3; `tensorrt_llm/bench/benchmark/low_latency.py` modified +1/-1; `tensorrt_llm/bench/benchmark/throughput.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/unittest/llmapi/apps/_test_openai_chat_guided_decoding.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14960 - [None][test] Update K2.5 andGLM-5 into CI Perf Test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14960
- Status/date: merged / 2026-06-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/glm5_fp4_2_nodes_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/glm5_fp4_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/glm5_fp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` and 23 files; associated commits `835fd6115bf7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 48 files, +2666/-41, 2937 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0 (108 lines); hunks: -0,0 +1,108; `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_8k1k_con1024_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0 (108 lines); hunks: -0,0 +1,108; `tests/scripts/perf/disaggregated/gb300_glm-5-fp4_1k1k_con4096_ctx1_dep2_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0 (108 lines); hunks: -0,0 +1,108; `tests/scripts/perf/disaggregated/gb300_glm-5-fp4_8k1k_con1024_ctx1_dep2_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0 (108 lines); hunks: -0,0 +1,108.
- Code diff details:
  - `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0 (108 lines); hunks: -0,0 +1,108
  - `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_8k1k_con1024_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0 (108 lines); hunks: -0,0 +1,108
  - `tests/scripts/perf/disaggregated/gb300_glm-5-fp4_1k1k_con4096_ctx1_dep2_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0 (108 lines); hunks: -0,0 +1,108
  - `tests/scripts/perf/disaggregated/gb300_glm-5-fp4_8k1k_con1024_ctx1_dep2_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0 (108 lines); hunks: -0,0 +1,108
  - `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_1k1k_con512_ctx1_dep4_gen1_dep32_eplb0_mtp3_ccb-NIXL.yaml` added +105/-0 (105 lines); hunks: -0,0 +1,105
- Key code excerpts:

```diff
diff -- tests/scripts/perf/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml
@@ -0,0 +1,108 @@
+metadata:
+  model_name: glm_5_nvfp4
+  precision: fp4
+  model_dir_name: GLM-5-NVFP4
+  supported_gpus:
+  - GB200
diff -- tests/scripts/perf/disaggregated/gb200_glm-5-fp4_8k1k_con1024_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml
@@ -0,0 +1,108 @@
+metadata:
+  model_name: glm_5_nvfp4
+  precision: fp4
+  model_dir_name: GLM-5-NVFP4
+  supported_gpus:
+  - GB200
diff -- tests/scripts/perf/disaggregated/gb300_glm-5-fp4_1k1k_con4096_ctx1_dep2_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml
@@ -0,0 +1,108 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0; `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_8k1k_con1024_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0; `tests/scripts/perf/disaggregated/gb300_glm-5-fp4_1k1k_con4096_ctx1_dep2_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0; `tests/scripts/perf/disaggregated/gb300_glm-5-fp4_8k1k_con1024_ctx1_dep2_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` added +108/-0; `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_1k1k_con512_ctx1_dep4_gen1_dep32_eplb0_mtp3_ccb-NIXL.yaml` added +105/-0; `tests/scripts/perf/disaggregated/gb200_glm-5-fp4_8k1k_con512_ctx1_dep4_gen1_dep32_eplb0_mtp3_ccb-NIXL.yaml` added +105/-0
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/qa/llm_perf_multinode.txt`, `tests/integration/test_lists/test-db/l0_b200_multi_gpus_perf_sanity.yml`, `tests/integration/test_lists/test-db/l0_gb200_multi_gpus_perf_sanity.yml`, `tests/integration/test_lists/test-db/l0_gb200_multi_nodes_perf_sanity_ctx1_node1_gpu4_gen1_node8_gpu32.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16524 - [None][feat] Default GLM-5 to the Python KV-cache transceiver

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16524
- Status/date: merged / 2026-07-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp4ep4_gentp4ep4_glm5_nvfp4_dp_tllm.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con512_ctx1_dep4_gen1_dep32_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_8k1k_con1024_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` and 13 files; associated commits `e16dcc54fde0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +110/-3, 299 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp4ep4_gentp4ep4_glm5_nvfp4_dp_tllm.yaml` modified +4/-2 (6 lines); hunks: -20,7 +20,8 @@ context_servers:; -55,5 +56,6 @@ generation_servers:; `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -61,6 +61,7 @@ worker_config:; -89,5 +90,6 @@ worker_config:; `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -66,6 +66,7 @@ worker_config:; -93,5 +94,6 @@ worker_config:; `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con512_ctx1_dep4_gen1_dep32_eplb0_mtp3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -63,6 +63,7 @@ worker_config:; -90,5 +91,6 @@ worker_config:.
- Code diff details:
  - `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp4ep4_gentp4ep4_glm5_nvfp4_dp_tllm.yaml` modified +4/-2 (6 lines); hunks: -20,7 +20,8 @@ context_servers:; -55,5 +56,6 @@ generation_servers:
  - `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -61,6 +61,7 @@ worker_config:; -89,5 +90,6 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -66,6 +66,7 @@ worker_config:; -93,5 +94,6 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con512_ctx1_dep4_gen1_dep32_eplb0_mtp3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -63,6 +63,7 @@ worker_config:; -90,5 +91,6 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_8k1k_con1024_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -66,6 +66,7 @@ worker_config:; -93,5 +94,6 @@ worker_config:
- Key code excerpts:

```diff
diff -- tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp4ep4_gentp4ep4_glm5_nvfp4_dp_tllm.yaml
@@ -20,7 +20,8 @@ context_servers:
-    backend: DEFAULT
+    backend: NIXL
+    transceiver_runtime: PYTHON
@@ -55,5 +56,6 @@ generation_servers:
-    backend: DEFAULT
+    backend: NIXL
diff -- tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml
@@ -61,6 +61,7 @@ worker_config:
+      transceiver_runtime: PYTHON
@@ -89,5 +90,6 @@ worker_config:
+      transceiver_runtime: PYTHON
diff -- tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml
@@ -66,6 +66,7 @@ worker_config:
+      transceiver_runtime: PYTHON
@@ -93,5 +94,6 @@ worker_config:
+      transceiver_runtime: PYTHON
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp4ep4_gentp4ep4_glm5_nvfp4_dp_tllm.yaml` modified +4/-2; `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con512_ctx1_dep4_gen1_dep32_eplb0_mtp3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_8k1k_con1024_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_8k1k_con1_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +2/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/disaggregated/test_configs/disagg_config_ctxtp4ep4_gentp4ep4_glm5_nvfp4_dp_tllm.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb256_mtp1_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_glm-5-fp4_1k1k_con512_ctx1_dep4_gen1_dep32_eplb0_mtp3_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18006 - [https://nvbugs/6329155][fix] Raise glm5 tep8 8k1k max_num_tokens to 8192 to fit isl=8192 prefill

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18006
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/glm5_fp4_blackwell.yaml`; associated commits `f6d7404652f4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +1/-2, 17 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/glm5_fp4_blackwell.yaml` modified +1/-1 (2 lines); hunks: -13,7 +13,7 @@ server_configs:.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/glm5_fp4_blackwell.yaml` modified +1/-1 (2 lines); hunks: -13,7 +13,7 @@ server_configs:
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/aggregated/glm5_fp4_blackwell.yaml
@@ -13,7 +13,7 @@ server_configs:
-    max_num_tokens: 256
+    max_num_tokens: 8192
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/glm5_fp4_blackwell.yaml` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/waives.txt`, `tests/scripts/perf-sanity/aggregated/glm5_fp4_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18388 - [None][doc] Update GLM-5 docs for GLM-5.3 and disaggregated serving

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18388
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md`; associated commits `6e6f506077cb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +63/-12, 155 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` modified +61/-11 (72 lines); hunks: -4,29 +4,44; -53,7 +68,7 @@ docker run --rm -it \.
- Code diff details:
  - `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` modified +61/-11 (72 lines); hunks: -4,29 +4,44; -53,7 +68,7 @@ docker run --rm -it \
- Key code excerpts:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md
@@ -4,29 +4,44 @@
-GLM-5 uses Multi-Latent Attention (MLA) with DeepSeek Sparse Attention (DSA). It shares the same architecture as DeepSeek V3.2 and reuses the `DeepseekV32ForCausalLM` code path in
+GLM-5 uses Multi-Latent Attention (MLA) with DeepSeek Sparse Attention (DSA). It shares the same architecture as DeepSeek V3.2 (with minor changes) and is served through the `GlmM
+This guide applies to the GLM-5 family, including GLM-5.2 and GLM-5.3. GLM-5.3 is a weight update over GLM-5.2 with the same architecture and code path, so the server configuratio
+### Validated Features
+The following features have been tested with GLM-5 on TensorRT LLM:
+* CUDA Graph
```

- Extracted files (not manually reviewed):
  - docs: `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md` modified +61/-11
- Risk and verification: This is mostly docs/examples in `docs/source/deployment-guide/deployment-guide-for-glm-5-on-trtllm.md`, `docs/source/models/supported-models.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #18470 - [None][test] validate GLM-5.2 feature support matrix

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18470
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/test_glm52.py`; associated commits `eeaaf59f38b3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +546/-218, 826 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/accuracy/test_glm52.py` added +529/-0 (529 lines); hunks: -0,0 +1,529; symbols: _ForceTokenLogitsProcessor, __init__, __call__, _force_token, touching `_ForceTokenLogitsProcessor, __init__, __call__`.
- Code diff details:
  - `tests/integration/defs/accuracy/test_glm52.py` added +529/-0 (529 lines); hunks: -0,0 +1,529; symbols: _ForceTokenLogitsProcessor, __init__, __call__, _force_token
- Key code excerpts:

```diff
diff -- tests/integration/defs/accuracy/test_glm52.py
@@ -0,0 +1,529 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/accuracy/test_glm52.py` added +529/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/.test_durations`, `tests/integration/defs/accuracy/test_glm52.py`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/defs/perf/pytorch_model_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19136 - [None][feat] Add GLM-5.3-Flash (glm5_next) support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19136
- Status/date: merged / 2026-09-28
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md`, `tensorrt_llm/_torch/configs/glm5_next.py`, `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py` and 7 files; associated commits `d21a8cebbd16`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 59 files, +8867/-142, 9860 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_glm5_next.py` added +2081/-0 (2081 lines); hunks: -0,0 +1,2081; symbols: Glm5NextSchedule, num_layers, attention_indices, mlp_indices, touching `Glm5NextSchedule, num_layers, attention_indices`; `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py` added +1210/-0 (1210 lines); hunks: -0,0 +1,1210; symbols: _image_encoder_cuda_graph_config, _text_dtype, _require_trtllm_vision_backend, _create_linear_weights, touching `_image_encoder_cuda_graph_config, _text_dtype, _require_trtllm_vision_backend`; `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py` added +172/-0 (172 lines); hunks: -0,0 +1,172; symbols: Glm5NextWeightAudit, remap_glm5_next_key, audit_glm5_next_checkpoint, glm5_next_is_quantized, touching `Glm5NextWeightAudit, remap_glm5_next_key, audit_glm5_next_checkpoint`; `tensorrt_llm/_torch/configs/glm5_next.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: Glm5NextTextConfig, __init__, Glm5NextVisionConfig, Glm5NextConfig, touching `Glm5NextTextConfig, __init__, Glm5NextVisionConfig`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_glm5_next.py` added +2081/-0 (2081 lines); hunks: -0,0 +1,2081; symbols: Glm5NextSchedule, num_layers, attention_indices, mlp_indices
  - `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py` added +1210/-0 (1210 lines); hunks: -0,0 +1,1210; symbols: _image_encoder_cuda_graph_config, _text_dtype, _require_trtllm_vision_backend, _create_linear_weights
  - `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py` added +172/-0 (172 lines); hunks: -0,0 +1,172; symbols: Glm5NextWeightAudit, remap_glm5_next_key, audit_glm5_next_checkpoint, glm5_next_is_quantized
  - `tensorrt_llm/_torch/configs/glm5_next.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: Glm5NextTextConfig, __init__, Glm5NextVisionConfig, Glm5NextConfig
  - `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` added +872/-0 (872 lines); hunks: -0,0 +1,872; symbols: test_config_fallback_round_trip, test_config_fallback_matches_native, test_text_processing_without_native_processor, test_mixed_processor_kwargs
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_glm5_next.py
@@ -0,0 +1,2081 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/modeling_glm5_next_vision.py
@@ -0,0 +1,1210 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py
@@ -0,0 +1,172 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_glm5_next.py` added +2081/-0; `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py` added +1210/-0; `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py` added +172/-0; `tensorrt_llm/_torch/configs/glm5_next.py` added +156/-0
  - tests: `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` added +872/-0; `tests/integration/defs/accuracy/test_glm53_flash.py` added +466/-0
  - docs: `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md` added +450/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/acceptance_length.yaml`, `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmmu.yaml`, `tests/integration/defs/accuracy/test_glm53_flash.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20127 - [None][feat] Support NVFP4 GLM-5.3-Flash checkpoints

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20127
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; associated commits `38e23b079392`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +405/-31, 581 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +99/-27 (126 lines); hunks: -34,6 +34,7; -377,6 +378,24 @@ def build_glm5_next_runtime_context(attn_metadata: Attentio...; symbols: build_glm5_next_runtime_context, glm5_next_text_quant_config, Glm5NextForCausalLM, __init__, touching `build_glm5_next_runtime_context, glm5_next_text_quant_config, Glm5NextForCausalLM`; `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py` modified +4/-4 (8 lines); hunks: -125,17 +125,17 @@ def audit_glm5_next_checkpoint(; symbols: audit_glm5_next_checkpoint, glm5_next_is_quantized, touching `audit_glm5_next_checkpoint, glm5_next_is_quantized`; `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +302/-0 (302 lines); hunks: -233,6 +233,11 @@ def test_mixed_processor_matches_separate_inputs(tensor_ima...; -419,6 +424,303 @@ def test_checkpoint_routes_vision_and_optional_mtp_separat...; symbols: test_mixed_processor_matches_separate_inputs, _materialize_meta, _config, test_checkpoint_routes_vision_and_optional_mtp_separately, touching `test_mixed_processor_matches_separate_inputs, _materialize_meta, _config`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +99/-27 (126 lines); hunks: -34,6 +34,7; -377,6 +378,24 @@ def build_glm5_next_runtime_context(attn_metadata: Attentio...; symbols: build_glm5_next_runtime_context, glm5_next_text_quant_config, Glm5NextForCausalLM, __init__
  - `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py` modified +4/-4 (8 lines); hunks: -125,17 +125,17 @@ def audit_glm5_next_checkpoint(; symbols: audit_glm5_next_checkpoint, glm5_next_is_quantized
  - `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +302/-0 (302 lines); hunks: -233,6 +233,11 @@ def test_mixed_processor_matches_separate_inputs(tensor_ima...; -419,6 +424,303 @@ def test_checkpoint_routes_vision_and_optional_mtp_separat...; symbols: test_mixed_processor_matches_separate_inputs, _materialize_meta, _config, test_checkpoint_routes_vision_and_optional_mtp_separately
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_glm5_next.py
@@ -34,6 +34,7 @@
+from ...quantization.mode import QuantAlgo
@@ -377,6 +378,24 @@ def build_glm5_next_runtime_context(attn_metadata: AttentionMetadata) -> Glm5Nex
+def glm5_next_text_quant_config(model_config: ModelConfig) -> ModelConfig:
+    """Copy ``model_config`` with checkpoint quantization exclusions renamed for the text runtime.
+    The checkpoint names text modules ``model.language_model.*``; the runtime omits the
+    ``language_model`` level. Which modules stay unquantized, including the MTP layer, is
diff -- tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py
@@ -125,17 +125,17 @@ def audit_glm5_next_checkpoint(
-    """Read block-FP8 construction from ModelConfig, rejecting other quantization modes.
+    """Read supported checkpoint quantization from ModelConfig.
-    if quant.quant_algo != QuantAlgo.FP8_BLOCK_SCALES:
+    if quant.quant_algo not in (QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4):
-            "glm5_next supports only the published FP8_BLOCK_SCALES checkpoint "
-            f"form or unquantized bf16 modules; got quant_algo={quant.quant_algo}"
diff -- tests/unittest/_torch/modeling/test_glm5_next_contracts.py
@@ -233,6 +233,11 @@ def test_mixed_processor_matches_separate_inputs(tensor_images):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +99/-27; `tensorrt_llm/_torch/models/checkpoints/hf/glm5_next_weight_mapper.py` modified +4/-4
  - tests: `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +302/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20251 - [None][perf] Score only visible pools on BF16 tensor cores in the GLM-5.3-Flash indexer

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20251
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; associated commits `172b96d051b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +148/-44, 372 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +8/-0 (8 lines); hunks: -1183,12 +1183,14 @@ def _select_and_attend_paged(; -1206,6 +1208,7 @@ def _select_and_attend_paged(; symbols: _select_and_attend_paged, forward_prefill, forward_decode, touching `_select_and_attend_paged, forward_prefill, forward_decode`; `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +31/-0 (31 lines); hunks: -686,6 +686,37 @@ def run(lengths, discard_prefix=False):; symbols: run, test_sparse_prefill_bounds_pool_scoring_by_largest_visible_length, touching `run, test_sparse_prefill_bounds_pool_scoring_by_largest_visible_length`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +8/-0 (8 lines); hunks: -1183,12 +1183,14 @@ def _select_and_attend_paged(; -1206,6 +1208,7 @@ def _select_and_attend_paged(; symbols: _select_and_attend_paged, forward_prefill, forward_decode
  - `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +31/-0 (31 lines); hunks: -686,6 +686,37 @@ def run(lengths, discard_prefix=False):; symbols: run, test_sparse_prefill_bounds_pool_scoring_by_largest_visible_length
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_glm5_next.py
@@ -1183,12 +1183,14 @@ def _select_and_attend_paged(
+        max_visible: int | None = None,
+        max_visible is an optional host bound on visible that limits scoring work.
@@ -1206,6 +1208,7 @@ def _select_and_attend_paged(
+            max_kv_len=max_visible,
@@ -1271,6 +1274,10 @@ def forward_prefill(
+        max_visible = max(
diff -- tests/unittest/_torch/modeling/test_glm5_next_contracts.py
@@ -686,6 +686,37 @@ def run(lengths, discard_prefix=False):
+@pytest.mark.cpu_only
+def test_sparse_prefill_bounds_pool_scoring_by_largest_visible_length():
+    """forward_prefill bounds pool scoring by the largest cached + new length.
+    Request 0 continues a cached prefix with a shorter chunk than request 1, so a
+    bound that ignored cached tokens would hide visible pools from top-k.
+    """
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +8/-0
  - tests: `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +31/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20547 - [None][fix] Pass every expert's input_scale to the glm5_next NVFP4 MoE loader

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20547
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; associated commits `9f83fc48056d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +25/-11, 101 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +17/-7 (24 lines); hunks: -636,7 +636,8 @@ def _fill_module(; -665,6 +666,12 @@ def _fill_module(; symbols: _fill_module, materialize, load_linear, touching `_fill_module, materialize, load_linear`; `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +8/-4 (12 lines); hunks: -523,14 +523,15 @@ def test_checkpoint_lazy_scalar_materialization(tmp_path)...; -546,20 +547,23 @@ def test_nvfp4_moe_loader_collects_local_expert_tensors()...; symbols: test_checkpoint_lazy_scalar_materialization, test_nvfp4_moe_loader_collects_local_expert_tensors, test_nvfp4_moe_loader_collects_expert_tensors, touching `test_checkpoint_lazy_scalar_materialization, test_nvfp4_moe_loader_collects_local_expert_tensors, test_nvfp4_moe_loader_collects_expert_tensors`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +17/-7 (24 lines); hunks: -636,7 +636,8 @@ def _fill_module(; -665,6 +666,12 @@ def _fill_module(; symbols: _fill_module, materialize, load_linear
  - `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +8/-4 (12 lines); hunks: -523,14 +523,15 @@ def test_checkpoint_lazy_scalar_materialization(tmp_path)...; -546,20 +547,23 @@ def test_nvfp4_moe_loader_collects_local_expert_tensors()...; symbols: test_checkpoint_lazy_scalar_materialization, test_nvfp4_moe_loader_collects_local_expert_tensors, test_nvfp4_moe_loader_collects_expert_tensors
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_glm5_next.py
@@ -636,7 +636,8 @@ def _fill_module(
-          filtered to ``initial_local_expert_ids``.
+          filtered to ``initial_local_expert_ids`` except for the scalar
+          ``input_scale``, which is passed for every expert.
@@ -665,6 +666,12 @@ def _fill_module(
+        experts_quant = getattr(experts, "quant_config", None)
+        quant_algo = experts_quant.quant_algo if experts_quant is not None else None
diff -- tests/unittest/_torch/modeling/test_glm5_next_contracts.py
@@ -523,14 +523,15 @@ def test_checkpoint_lazy_scalar_materialization(tmp_path) -> None:
-def test_nvfp4_moe_loader_collects_local_expert_tensors() -> None:
+def test_nvfp4_moe_loader_collects_expert_tensors() -> None:
+    experts.num_experts = 4
@@ -546,20 +547,23 @@ def test_nvfp4_moe_loader_collects_local_expert_tensors() -> None:
+    # Weights come from local experts only; input_scale comes from every
+    # expert so each rank reduces the same layer-wide activation scale.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +17/-7
  - tests: `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +8/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20389 - [None][perf] GLM-5.3-Flash: share KDA verify offsets, fuse mHC in every phase, BF16 router GEMM

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20389
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_glm5_next.py`; associated commits `5cf7459e9720`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +41/-29, 182 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +41/-29 (70 lines); hunks: -867,6 +867,7 @@ def __init__(; -879,7 +880,13 @@ def __init__(; symbols: __init__, forward_verify, Glm5NextGate, touching `__init__, forward_verify, Glm5NextGate`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +41/-29 (70 lines); hunks: -867,6 +867,7 @@ def __init__(; -879,7 +880,13 @@ def __init__(; symbols: __init__, forward_verify, Glm5NextGate
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_glm5_next.py
@@ -867,6 +867,7 @@ def __init__(
+        aux_stream: torch.cuda.Stream | None = None,
@@ -879,7 +880,13 @@ def __init__(
-        super().__init__(config, layer_idx, mapping=mapping, allreduce_strategy=allreduce_strategy)
+        super().__init__(
+            config,
+            layer_idx,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +41/-29
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_glm5_next.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20454 - [TRTLLM-16480][perf] Speed up GLM-5.3-Flash sparse attention

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20454
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md`, `tensorrt_llm/_torch/models/modeling_glm5_next.py`; associated commits `ef913d39b3b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +445/-65, 766 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +9/-9 (18 lines); hunks: -31,6 +31,7; -273,12 +274,12 @@ def build(; symbols: build, forward_verify, touching `build, forward_verify`; `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md` modified +1/-1 (2 lines); hunks: -148,7 +148,7 @@ kv_cache_config:.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +9/-9 (18 lines); hunks: -31,6 +31,7; -273,12 +274,12 @@ def build(; symbols: build, forward_verify
  - `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md` modified +1/-1 (2 lines); hunks: -148,7 +148,7 @@ kv_cache_config:
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_glm5_next.py
@@ -31,6 +31,7 @@
+from ..._utils import async_tensor_h2d
@@ -273,12 +274,12 @@ def build(
-        as_dev = lambda vals, dtype: torch.tensor(vals, dtype=dtype, device=device)  # noqa: E731
+        # Pinned non-blocking copies do not wait for the GPU work already queued.
-            positions=as_dev(positions, torch.long),
-            request_ids=as_dev(request_ids, torch.int32),
diff -- docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md
@@ -148,7 +148,7 @@ kv_cache_config:
-To use FP8 KV cache with any of these aggregated-serving configurations, add `dtype: fp8` under `kv_cache_config`. This halves latent KV storage; indexer and KDA state precision a
+To use FP8 KV cache with any of these aggregated-serving configurations, add `dtype: fp8` under `kv_cache_config`. This halves latent KV storage; indexer and KDA state precision a
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +9/-9
  - docs: `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_glm5_next.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20742 - [None][fix] Keep GLM-5.3-Flash MTP draft layers in the target KV cache

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20742
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; associated commits `82b619017641`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +27/-1, 49 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +20/-0 (20 lines); hunks: -336,6 +336,26 @@ def test_mtp_rejects_unsupported_attention_dp_lm_head_shard...; symbols: test_mtp_rejects_unsupported_attention_dp_lm_head_sharding, test_mtp_draft_layers_share_the_target_kv_cache, test_model_type_recognition_does_not_hide_missing_schedule, touching `test_mtp_rejects_unsupported_attention_dp_lm_head_sharding, test_mtp_draft_layers_share_the_target_kv_cache, test_model_type_recognition_does_not_hide_missing_schedule`; `tensorrt_llm/_torch/speculative/utils.py` modified +7/-1 (8 lines); hunks: -16,7 +16,7; -825,6 +825,12 @@ def update_spec_config_from_model_config(spec_config,; symbols: update_spec_config_from_model_config, touching `update_spec_config_from_model_config`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +20/-0 (20 lines); hunks: -336,6 +336,26 @@ def test_mtp_rejects_unsupported_attention_dp_lm_head_shard...; symbols: test_mtp_rejects_unsupported_attention_dp_lm_head_sharding, test_mtp_draft_layers_share_the_target_kv_cache, test_model_type_recognition_does_not_hide_missing_schedule
  - `tensorrt_llm/_torch/speculative/utils.py` modified +7/-1 (8 lines); hunks: -16,7 +16,7; -825,6 +825,12 @@ def update_spec_config_from_model_config(spec_config,; symbols: update_spec_config_from_model_config
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_glm5_next_contracts.py
@@ -336,6 +336,26 @@ def test_mtp_rejects_unsupported_attention_dp_lm_head_sharding():
+@pytest.mark.cpu_only
+@pytest.mark.parametrize(
+    ("model_config", "separate"),
+    [
+        (_config(), False),
+        (_config().text_config, False),
diff -- tensorrt_llm/_torch/speculative/utils.py
@@ -16,7 +16,7 @@
-from ..pyexecutor.config_utils import (is_nemotron_hybrid,
+from ..pyexecutor.config_utils import (is_glm5_next, is_nemotron_hybrid,
@@ -825,6 +825,12 @@ def update_spec_config_from_model_config(spec_config,
+    if is_glm5_next(model_config):
+        # The glm_kpool slot tables live in the recurrent metadata and are not
+        # switched by draft_kv_cache_context. Keep the MTP layers in the
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +20/-0
  - runtime: `tensorrt_llm/_torch/speculative/utils.py` modified +7/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20680 - [None][test] Add Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash and GLM-5.3-Flash perf-sanity cases; reset perf-sanity timeouts

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20680
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml`; associated commits `e9d64fd54d5b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +514/-85, 822 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` added +57/-0 (57 lines); hunks: -0,0 +1,57.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` added +57/-0 (57 lines); hunks: -0,0 +1,57
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml
@@ -0,0 +1,57 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# GLM-5.3-Flash FP8 (Glm5NextForConditionalGeneration: KDA + sparse-MLA
+# glm_kpool layers) on one 4xGB300 tray, TP4 / EP4, TRTLLM MoE, MTP3.
+# The engine settings follow the GLM-5.3-Flash tp4_mtp3 serving config:
+# batch 32, 8192 tokens, chunked prefill, overlap scheduler, CUDA graphs
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` added +57/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20517 - [None][feat] Staircase: GLM-5.2 NVFP4 low-latency decode target for Rubin (modeling_v2, TP16)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20517
- Status/date: merged / 2026-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`; associated commits `e707e62fc4d3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 162 files, +28988/-1, 29182 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: _qualified, _on_sm103, _llm_args, _model_config, touching `_qualified, _on_sm103, _llm_args`; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/modeling.py` added +1978/-0 (1978 lines); hunks: -0,0 +1,1978; symbols: PrefillTarget, __init__, forward, _DraftState, touching `PrefillTarget, __init__, forward`; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/_model.py` added +1234/-0 (1234 lines); hunks: -0,0 +1,1234; symbols: moe_reduce_add_shared_output, _static_nvfp4_input_scale, Glm52Linear, __init__, touching `moe_reduce_add_shared_output, _static_nvfp4_input_scale, Glm52Linear`; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/_weight_loader.py` added +594/-0 (594 lines); hunks: -0,0 +1,594; symbols: weight_dequant_kernel, weight_dequant, grid, Glm52WeightLoader, touching `weight_dequant_kernel, weight_dequant, grid`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: _qualified, _on_sm103, _llm_args, _model_config
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/modeling.py` added +1978/-0 (1978 lines); hunks: -0,0 +1,1978; symbols: PrefillTarget, __init__, forward, _DraftState
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/_model.py` added +1234/-0 (1234 lines); hunks: -0,0 +1,1234; symbols: moe_reduce_add_shared_output, _static_nvfp4_input_scale, Glm52Linear, __init__
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/_weight_loader.py` added +594/-0 (594 lines); hunks: -0,0 +1,594; symbols: weight_dequant_kernel, weight_dequant, grid, Glm52WeightLoader
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/ops/spec/_draft_glue_rmsnorm.py` added +457/-0 (457 lines); hunks: -0,0 +1,457; symbols: _predicate_cols, DraftGlueRMSNormKernel, __init__, _smem_size_in_bytes
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py
@@ -0,0 +1,152 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GLM-5.2 target routing, driven by synthetic configs on CPU."""
+import pytest
+import torch
+from transformers import PretrainedConfig
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/modeling.py
@@ -0,0 +1,1978 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GLM-5.2-NVFP4 on 16 Rubin GPUs (sm107), tp16: model construction and forward.
+This target serves the generation side of a disaggregated deployment. Its
+context server hands over its MLA KV cache and DSA indexer K cache. The target
+owns its modules and weight loader, with checkpoint and cache layouts matching
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/_model.py
@@ -0,0 +1,1234 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` added +152/-0
  - runtime: `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/modeling.py` added +1978/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/_model.py` added +1234/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/_weight_loader.py` added +594/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/ops/spec/_draft_glue_rmsnorm.py` added +457/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/_mtp.py` added +367/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__tp16/ops/attention/sparse_mla_flash_decode.py` added +363/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21080 - [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21080
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_glm53-flash-fp8_8k1k_con16_ctx1_tep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml`; associated commits `1c661a0927b1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1315/-15, 1477 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_nvfp4_grace_blackwell.yaml` added +122/-0 (122 lines); hunks: -0,0 +1,122; `tests/scripts/perf-sanity/disaggregated/gb300_glm53-flash-fp8_8k1k_con16_ctx1_tep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml` added +114/-0 (114 lines); hunks: -0,0 +1,114; `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` modified +106/-6 (112 lines); hunks: -2,12 +2,21; -55,3 +64,94 @@ server_configs:.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_nvfp4_grace_blackwell.yaml` added +122/-0 (122 lines); hunks: -0,0 +1,122
  - `tests/scripts/perf-sanity/disaggregated/gb300_glm53-flash-fp8_8k1k_con16_ctx1_tep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml` added +114/-0 (114 lines); hunks: -0,0 +1,114
  - `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` modified +106/-6 (112 lines); hunks: -2,12 +2,21; -55,3 +64,94 @@ server_configs:
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_nvfp4_grace_blackwell.yaml
@@ -0,0 +1,122 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# GLM-5.3-Flash NVFP4 (nvidia/GLM-5.3-Flash-NVFP4: NVFP4 routed experts and
+# dense layers; attention and the MTP layer stay unquantized) on one 4xGB300
+# tray, TP4 / EP4, MTP3, at concurrency 16 and then 1. Same engine settings as
+# the FP8 tp4_mtp3 case in gb300_glm53_flash_fp8_grace_blackwell.yaml, except:
diff -- tests/scripts/perf-sanity/disaggregated/gb300_glm53-flash-fp8_8k1k_con16_ctx1_tep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml
@@ -0,0 +1,114 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# GLM-5.3-Flash FP8 (Glm5NextForConditionalGeneration), disaggregated E2E, 8K ISL /
+# 1K OSL at concurrency 16, on two 4xGB300 trays: 1 ctx worker + 1 gen worker, each
+# TP4 / EP4. This is the disaggregated recipe of the GLM-5.3-Flash deployment guide:
+# the Python NIXL transceiver on both workers, MTP3 on both, and the ctx worker
diff -- tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml
@@ -2,12 +2,21 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_nvfp4_grace_blackwell.yaml` added +122/-0; `tests/scripts/perf-sanity/disaggregated/gb300_glm53-flash-fp8_8k1k_con16_ctx1_tep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml` added +114/-0; `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` modified +106/-6
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_glm53-flash-fp8_8k1k_con16_ctx1_tep4_gen1_tep4_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20755 - [None][perf] Speed up GLM-5.3-Flash serving on Blackwell

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20755
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md`, `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; associated commits `2fe91cdfc9b2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +755/-61, 1152 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +153/-35 (188 lines); hunks: -283,6 +283,54 @@ def build(; -312,6 +360,9 @@ class Glm5NextRuntimeContext:; symbols: build, Glm5NextGenerationRows, Glm5NextRuntimeContext, touching `build, Glm5NextGenerationRows, Glm5NextRuntimeContext`; `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py` modified +3/-2 (5 lines); hunks: -936,8 +936,9 @@ def call_with_text_prompt(; symbols: call_with_text_prompt, touching `call_with_text_prompt`; `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +21/-1 (22 lines); hunks: -113,14 +113,16 @@ def test_text_processing_without_native_processor(monkeypa...; -375,6 +377,24 @@ def test_allreduce_defaults_honor_user_strategy(override):; symbols: test_text_processing_without_native_processor, test_allreduce_defaults_honor_user_strategy, test_moe_auto_backend_prefers_trtllm_gen_on_blackwell, test_mtp_rejects_unsupported_attention_dp_lm_head_sharding, touching `test_text_processing_without_native_processor, test_allreduce_defaults_honor_user_strategy, test_moe_auto_backend_prefers_trtllm_gen_on_blackwell`; `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md` modified +6/-2 (8 lines); hunks: -94,6 +94,10 @@ If you want to use the latest main branch, you can build from...; -445,6 +449,6 @@ $$.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +153/-35 (188 lines); hunks: -283,6 +283,54 @@ def build(; -312,6 +360,9 @@ class Glm5NextRuntimeContext:; symbols: build, Glm5NextGenerationRows, Glm5NextRuntimeContext
  - `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py` modified +3/-2 (5 lines); hunks: -936,8 +936,9 @@ def call_with_text_prompt(; symbols: call_with_text_prompt
  - `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +21/-1 (22 lines); hunks: -113,14 +113,16 @@ def test_text_processing_without_native_processor(monkeypa...; -375,6 +377,24 @@ def test_allreduce_defaults_honor_user_strategy(override):; symbols: test_text_processing_without_native_processor, test_allreduce_defaults_honor_user_strategy, test_moe_auto_backend_prefers_trtllm_gen_on_blackwell, test_mtp_rejects_unsupported_attention_dp_lm_head_sharding
  - `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md` modified +6/-2 (8 lines); hunks: -94,6 +94,10 @@ If you want to use the latest main branch, you can build from...; -445,6 +449,6 @@ $$
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_glm5_next.py
@@ -283,6 +283,54 @@ def build(
+@dataclass(frozen=True)
+class Glm5NextGenerationRows:
+    """Device-side rows of the generation requests of one forward.
+    Built once per forward from the live ``kv_lens`` and shared by every sparse
+    layer, so each derived length tensor is one kernel per forward rather than
+    per layer. ``positions`` is ``[B]`` for plain decode and ``[B, T]`` while a
diff -- tensorrt_llm/_torch/models/modeling_glm5_next_vision.py
@@ -936,8 +936,9 @@ def call_with_text_prompt(
-            input_ids = self._tokenizer(text_prompt, return_tensors="pt").input_ids
-            return input_ids[0].to(torch.int32).tolist(), None
+            # A Python list straight from the tokenizer: a tensor round trip costs
+            # milliseconds on long prompts.
+            return self._tokenizer(text_prompt).input_ids, None
diff -- tests/unittest/_torch/modeling/test_glm5_next_contracts.py
@@ -113,14 +113,16 @@ def test_text_processing_without_native_processor(monkeypatch):
-    tokenizer = Mock(return_value=SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]])))
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +153/-35; `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py` modified +3/-2
  - tests: `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +21/-1
  - docs: `docs/source/deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md` modified +6/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20662 - [TRTLLM-16980][feat] modeling_v2: GLM-5.2-NVFP4 sm_103 tep4 target

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20662
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/__init__.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/activation/__init__.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/activation/test_modeling_v2_cute_dsl_dense_swiglu.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/__init__.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_convert_req_index_to_global.py` and 36 files; associated commits `592bd6fd8d9c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 188 files, +45792/-21, 34837 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_append_paged_kv_assign_q.py` added +777/-0 (777 lines); hunks: -0,0 +1,777; symbols: _compare, _MlaCtxEnv, __init__, prepare_metadata, touching `_compare, _MlaCtxEnv, __init__`; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_generation.py` added +723/-0 (723 lines); hunks: -0,0 +1,723; symbols: _compare, _MlaEnv, __init__, prepare_metadata, touching `_compare, _MlaEnv, __init__`; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/comm/_cute_dsl_allreduce_op_matrix.py` added +649/-0 (649 lines); hunks: -0,0 +1,649; symbols: _launched, _assert_state, _seed, _randn, touching `_launched, _assert_state, _seed`; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_cute_dsl_sparse_mla_prefill.py` added +385/-0 (385 lines); hunks: -0,0 +1,385; symbols: _band, _compare, _build, _build_dense, touching `_band, _compare, _build`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_append_paged_kv_assign_q.py` added +777/-0 (777 lines); hunks: -0,0 +1,777; symbols: _compare, _MlaCtxEnv, __init__, prepare_metadata
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_generation.py` added +723/-0 (723 lines); hunks: -0,0 +1,723; symbols: _compare, _MlaEnv, __init__, prepare_metadata
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/comm/_cute_dsl_allreduce_op_matrix.py` added +649/-0 (649 lines); hunks: -0,0 +1,649; symbols: _launched, _assert_state, _seed, _randn
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_cute_dsl_sparse_mla_prefill.py` added +385/-0 (385 lines); hunks: -0,0 +1,385; symbols: _band, _compare, _build, _build_dense
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_cute_dsl_mla_rope_generation.py` added +309/-0 (309 lines); hunks: -0,0 +1,309; symbols: _assert_bytes_equal, _assert_roped, _MlaEnv, __init__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_append_paged_kv_assign_q.py
@@ -0,0 +1,777 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GPU test for the GLM-5.2 target's mla_rope_append_paged_kv_assign_q entry.
+The op reads paged-KV-cache addressing tensors and cumulative-length
+tensors that the runtime normally derives from a KVCacheManager and a
+TrtllmAttentionMetadata prepared with enable_context_mla_with_cached_kv=True.
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_generation.py
@@ -0,0 +1,723 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GPU test for the GLM-5.2 target's mla_rope_generation entry.
+The op reads paged-KV-cache addressing tensors and per-sequence length
+tensors that the runtime normally derives from a KVCacheManager and a
+prepared TrtllmAttentionMetadata. The test builds that state for real -- an
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/comm/_cute_dsl_allreduce_op_matrix.py
@@ -0,0 +1,649 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_append_paged_kv_assign_q.py` added +777/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_generation.py` added +723/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/comm/_cute_dsl_allreduce_op_matrix.py` added +649/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_cute_dsl_sparse_mla_prefill.py` added +385/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_cute_dsl_mla_rope_generation.py` added +309/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_cute_dsl_sparse_mla_decode.py` added +298/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_append_paged_kv_assign_q.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_mla_rope_generation.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/comm/_cute_dsl_allreduce_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_cute_dsl_sparse_mla_prefill.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20639 - [None][feat] Run GLM-5.3-Flash sparse attention on SM120 through FlashInfer

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20639
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/test_glm53_flash.py`; associated commits `0e4b343f4cf0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +286/-2, 373 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/accuracy/test_glm53_flash.py` modified +17/-0 (17 lines); hunks: -467,3 +467,20 @@ def _assert_repeated_request_is_deterministic(llm: LLM) ->...; symbols: _assert_repeated_request_is_deterministic, TestGLM53FlashNVFP4, test_tep, touching `_assert_repeated_request_is_deterministic, TestGLM53FlashNVFP4, test_tep`; `tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/backend.py` modified +82/-2 (84 lines); hunks: -21,8 +21,10; -35,6 +37,7; symbols: GlmKpoolSparseAttention, _dispatch_sparse_core, _dispatch_sparse_core_sm120, _finalize_output, touching `GlmKpoolSparseAttention, _dispatch_sparse_core, _dispatch_sparse_core_sm120`; `tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/kernels.py` modified +79/-0 (79 lines); hunks: -84,6 +84,85 @@ def gather_fp8_kv_rows(; symbols: gather_fp8_kv_rows, _pack_glm53_kv_rows_kernel, pack_glm53_kv_rows, touching `gather_fp8_kv_rows, _pack_glm53_kv_rows_kernel, pack_glm53_kv_rows`.
- Code diff details:
  - `tests/integration/defs/accuracy/test_glm53_flash.py` modified +17/-0 (17 lines); hunks: -467,3 +467,20 @@ def _assert_repeated_request_is_deterministic(llm: LLM) ->...; symbols: _assert_repeated_request_is_deterministic, TestGLM53FlashNVFP4, test_tep
  - `tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/backend.py` modified +82/-2 (84 lines); hunks: -21,8 +21,10; -35,6 +37,7; symbols: GlmKpoolSparseAttention, _dispatch_sparse_core, _dispatch_sparse_core_sm120, _finalize_output
  - `tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/kernels.py` modified +79/-0 (79 lines); hunks: -84,6 +84,85 @@ def gather_fp8_kv_rows(; symbols: gather_fp8_kv_rows, _pack_glm53_kv_rows_kernel, pack_glm53_kv_rows
- Key code excerpts:

```diff
diff -- tests/integration/defs/accuracy/test_glm53_flash.py
@@ -467,3 +467,20 @@ def _assert_repeated_request_is_deterministic(llm: LLM) -> None:
+class TestGLM53FlashNVFP4(LlmapiAccuracyTestHarness):
+    """GLM-5.3-Flash NVFP4 (FP8 KV cache) accuracy on Blackwell, including SM120."""
+    MODEL_NAME = "zai-org/GLM-5.3-Flash"
+    MODEL_PATH = f"{llm_models_root()}/GLM-5.3-Flash-NVFP4"
+    @skip_pre_blackwell
+    @pytest.mark.skip_less_mpi_world_size(4)
diff -- tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/backend.py
@@ -21,8 +21,10 @@
-in bounded query chunks when needed. Prepared GLM page tables and live TRTLLM
-lengths provide the same cache contract for prefill, decode and verification.
+in bounded query chunks when needed. On SM120/SM121, FlashInfer's GLM53_NOPE
+sparse MLA reads the selected FP8 rows, packed with inline scales in the same
+bounded query chunks. Prepared GLM page tables and live TRTLLM lengths provide
+the same cache contract for prefill, decode and verification.
diff -- tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/kernels.py
@@ -84,6 +84,85 @@ def gather_fp8_kv_rows(
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/accuracy/test_glm53_flash.py` modified +17/-0
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/backend.py` modified +82/-2; `tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/kernels.py` modified +79/-0
- Risk and verification: The selected diff files include tests in `tests/integration/defs/accuracy/test_glm53_flash.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21500 - [None][test] Add coverage for Glm5NextForConditionalGeneration

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21500
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; associated commits `b13f9b6a2564`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +138/-0, 145 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +138/-0 (138 lines); hunks: -38,6 +38,144; symbols: test_registered_vlm_text_forward, make_metadata, get_latent_state_buffer, get_index_state_buffer, touching `test_registered_vlm_text_forward, make_metadata, get_latent_state_buffer`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +138/-0 (138 lines); hunks: -38,6 +38,144; symbols: test_registered_vlm_text_forward, make_metadata, get_latent_state_buffer, get_index_state_buffer
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_glm5_next_contracts.py
@@ -38,6 +38,144 @@
+@pytest.mark.skipif(
+    not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 10,
+    reason="requires Blackwell sparse MLA",
+)
+@torch.no_grad()
+def test_registered_vlm_text_forward():
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +138/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21832 - [None][test] Remove GLM-5, Qwen3 and DSV4-Pro gen_only perf-sanity cases; add MiniMax-M3, Kimi-K3 and GLM-5.3-Flash cases

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21832
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml`; associated commits `c4f5a1685c27`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +528/-276, 1171 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` modified +40/-0 (40 lines); hunks: -17,6 +17,14; -106,6 +114,38 @@ server_configs:.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` modified +40/-0 (40 lines); hunks: -17,6 +17,14; -106,6 +114,38 @@ server_configs:
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml
@@ -17,6 +17,14 @@
+# - dep4_mtp3_fp8kv_maxseq16k_8k1k: the GLM-5.3-Flash attention-DP serve
+#   command as written: TP4 / EP4 with attention DP, batch 64 per rank, 4096
+#   tokens, max_seq_len 16384, chunked prefill, CUDA graphs up to batch 64 with
+#   padding, FP8 KV cache at fraction 0.5, MTP3, TRTLLM MoE, and every other
+#   argument at its default. Only the pinned acceptance above and
+#   disable_mm_encoder are added: the benchmark is text-only, and the CI image's
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml` modified +40/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21787 - [None][feat] Add Modeling V2 GLM-5.3-Flash NVFP4 targets on SM100 with fused MTP-Eagle

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21787
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/modeling_v2/glm5_next/__init__.py`, `tests/integration/defs/accuracy/modeling_v2/glm5_next/_common.py`, `tests/integration/defs/accuracy/modeling_v2/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/__init__.py`, `tests/integration/defs/accuracy/modeling_v2/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/test_glm5_next.py`, `tests/integration/defs/accuracy/modeling_v2/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/__init__.py` and 8 files; associated commits `1293d5b04a00`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +6303/-0, 3922 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/spec/test_modeling_v2_mtp_step.py` added +310/-0 (310 lines); hunks: -0,0 +1,310; symbols: _AcceptanceRecorder, __init__, update_mamba_states, _Metadata, touching `_AcceptanceRecorder, __init__, update_mamba_states`; `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py` added +179/-0 (179 lines); hunks: -0,0 +1,179; symbols: _qualified, _on_sm100, _llm_args, _flash_config, touching `_qualified, _on_sm100, _llm_args`; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/__init__.py` added +3/-0 (3 lines); hunks: -0,0 +1,3; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/__init__.py` added +3/-0 (3 lines); hunks: -0,0 +1,3.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/spec/test_modeling_v2_mtp_step.py` added +310/-0 (310 lines); hunks: -0,0 +1,310; symbols: _AcceptanceRecorder, __init__, update_mamba_states, _Metadata
  - `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py` added +179/-0 (179 lines); hunks: -0,0 +1,179; symbols: _qualified, _on_sm100, _llm_args, _flash_config
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/__init__.py` added +3/-0 (3 lines); hunks: -0,0 +1,3
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/__init__.py` added +3/-0 (3 lines); hunks: -0,0 +1,3
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/__init__.py` added +3/-0 (3 lines); hunks: -0,0 +1,3
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/spec/test_modeling_v2_mtp_step.py
@@ -0,0 +1,310 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The GLM-5.3-Flash MTP-fused target's in-model MTP step against the stock MTP-Eagle worker.
+Both run on the same synthetic batch -- context requests and generation requests whose drafts are accepted to
+different depths -- with a toy MTP layer that records the attention-metadata lengths of every draft step. The step
+must return what the worker returns, draft on the metadata the worker drafts on, commit the same accepted counts to
diff -- tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py
@@ -0,0 +1,179 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GLM-5.3-Flash target routing, driven by synthetic configs on CPU."""
+import pytest
+import torch
+from transformers import PretrainedConfig
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/__init__.py
@@ -0,0 +1,3 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/spec/test_modeling_v2_mtp_step.py` added +310/-0; `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py` added +179/-0; `tests/integration/defs/accuracy/modeling_v2/glm5_next/_common.py` added +88/-0; `tests/integration/defs/accuracy/modeling_v2/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/test_glm5_next.py` added +40/-0
  - runtime: `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/__init__.py` added +3/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/__init__.py` added +3/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/__init__.py` added +3/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/__init__.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/spec/test_modeling_v2_mtp_step.py`, `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py`, `tests/integration/defs/accuracy/modeling_v2/glm5_next/_common.py`, `tests/integration/defs/accuracy/modeling_v2/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/test_glm5_next.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22032 - [https://nvbugs/7024242][fix] Scope the GLM-5.2 sm_103 tp8 accuracy engine's environment overrides

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22032
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/test_accuracy.py`; associated commits `2eee1ce05b8e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +5/-3, 36 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/test_accuracy.py` modified +5/-2 (7 lines); hunks: -35,6 +35,7; -52,7 +53,6 @@ class TestModelingV2Glm52Nvfp4Sm103Tp8(LlmapiAccuracyTestHarne...; symbols: TestModelingV2Glm52Nvfp4Sm103Tp8, _llm_kwargs, _evaluate, touching `TestModelingV2Glm52Nvfp4Sm103Tp8, _llm_kwargs, _evaluate`.
- Code diff details:
  - `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/test_accuracy.py` modified +5/-2 (7 lines); hunks: -35,6 +35,7; -52,7 +53,6 @@ class TestModelingV2Glm52Nvfp4Sm103Tp8(LlmapiAccuracyTestHarne...; symbols: TestModelingV2Glm52Nvfp4Sm103Tp8, _llm_kwargs, _evaluate
- Key code excerpts:

```diff
diff -- tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/test_accuracy.py
@@ -35,6 +35,7 @@
+from ..._env import scoped_env_overrides
@@ -52,7 +53,6 @@ class TestModelingV2Glm52Nvfp4Sm103Tp8(LlmapiAccuracyTestHarness):
-            env_overrides=dict(_SM103_RANK_ENV),
@@ -70,7 +70,10 @@ def _llm_kwargs(*, draft_len: int, kv_dtype: str, moe_backend: str, batch: int)
-        with LLM(self.MODEL_PATH, **llm_kwargs) as llm:
+        with (
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/test_accuracy.py` modified +5/-2
- Risk and verification: The selected diff files include tests in `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/test_accuracy.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21695 - [None][perf] modeling_v2 GLM-5.2 NVFP4 sm_103 tep4: faster prefill and decode, MTP3 / MTP5, long-context decode

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21695
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_accuracy.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/activation/test_modeling_v2_cute_dsl_swiglu_mxf8.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/activation/test_modeling_v2_cute_dsl_swiglu_rows.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_cute_dsl_fp8_paged_mqa_logits.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/attention/test_modeling_v2_cute_dsl_indexer_k_cache_update.py` and 52 files; associated commits `9da79606022d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 211 files, +38705/-2887, 40571 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_wide_decode_routing.py` added +903/-0 (903 lines); hunks: -0,0 +1,903; symbols: _aligned, _runner, core_for, record, touching `_aligned, _runner, core_for`; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_wide_decode_capture.py` added +656/-0 (656 lines); hunks: -0,0 +1,656; symbols: _seed, _sf_atoms, _nvfp4, _experts, touching `_seed, _sf_atoms, _nvfp4`; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_acc_padded.py` added +535/-0 (535 lines); hunks: -0,0 +1,535; symbols: _seed, _pow2, _sf_atoms, _nvfp4, touching `_seed, _pow2, _sf_atoms`; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_unpad.py` added +528/-0 (528 lines); hunks: -0,0 +1,528; symbols: _seed, _pow2, _sf_atoms, _nvfp4, touching `_seed, _pow2, _sf_atoms`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_wide_decode_routing.py` added +903/-0 (903 lines); hunks: -0,0 +1,903; symbols: _aligned, _runner, core_for, record
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_wide_decode_capture.py` added +656/-0 (656 lines); hunks: -0,0 +1,656; symbols: _seed, _sf_atoms, _nvfp4, _experts
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_acc_padded.py` added +535/-0 (535 lines); hunks: -0,0 +1,535; symbols: _seed, _pow2, _sf_atoms, _nvfp4
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_unpad.py` added +528/-0 (528 lines); hunks: -0,0 +1,528; symbols: _seed, _pow2, _sf_atoms, _nvfp4
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/comm/_cute_dsl_allreduce_op_matrix.py` modified +488/-24 (512 lines); hunks: -1,12 +1,13; -42,7 +43,8; symbols: _launched, _weight, _global_scale, _wide_shape
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_wide_decode_routing.py
@@ -0,0 +1,903 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Which GEMM the GLM-5.2 target's call sites pick for a step's row count, by engine and phase.
+MTP3 / MTP5 decode steps carry 128 / 192 rows (32 sequences x 4 / 6), above the 64 rows that
+otherwise tell a decode step from a context one. The target records the phase where it routes
+the step (`_select_target` sets `_wide_decode`), and only then sends rows above 64 to the MTP
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_wide_decode_capture.py
@@ -0,0 +1,656 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GPU test: the trunk's routed MoE layer at a decode row count above 64, captured in a CUDA
+graph and replayed.
+MTP3 / MTP5 verify steps and draft step 0 carry 32 x (D + 1) = 128 / 192 rows (fewer at a
+smaller padded batch), and the engine runs them inside its captured decode graph. Above 64
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_acc_padded.py
@@ -0,0 +1,535 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_wide_decode_routing.py` added +903/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_wide_decode_capture.py` added +656/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_acc_padded.py` added +535/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_unpad.py` added +528/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/comm/_cute_dsl_allreduce_op_matrix.py` modified +488/-24; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_wide_decode_replicas.py` added +512/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_wide_decode_routing.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_wide_decode_capture.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_acc_padded.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_modeling_v2_moe_decode_unpad.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21585 - [None][feat] StairCase: GLM-5.2 NVFP4 Rubin high-throughput target

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21585
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/__init__.py`, `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/test_accuracy.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`; associated commits `c2ea6bc52ab4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 80 files, +31313/-3, 17662 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` modified +81/-0 (81 lines); hunks: -173,3 +173,84 @@ def test_glm52_unsupported_kv_cache_does_not_match(_on_sm10...; symbols: test_glm52_unsupported_kv_cache_does_not_match, test_glm52_high_throughput_matches, test_glm52_high_throughput_near_misses, test_glm52_high_throughput_declines_sm103, touching `test_glm52_unsupported_kv_cache_does_not_match, test_glm52_high_throughput_matches, test_glm52_high_throughput_near_misses`; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/__init__.py` added +7/-0 (7 lines); hunks: -0,0 +1,7; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/attention/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` modified +81/-0 (81 lines); hunks: -173,3 +173,84 @@ def test_glm52_unsupported_kv_cache_does_not_match(_on_sm10...; symbols: test_glm52_unsupported_kv_cache_does_not_match, test_glm52_high_throughput_matches, test_glm52_high_throughput_near_misses, test_glm52_high_throughput_declines_sm103
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/__init__.py` added +7/-0 (7 lines); hunks: -0,0 +1,7
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/attention/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/gemm/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py
@@ -173,3 +173,84 @@ def test_glm52_unsupported_kv_cache_does_not_match(_on_sm107, checkpoint_algo, d
+_GLM52_HIGH_THROUGHPUT_TARGET = (
+    "models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.modeling."
+    "ModelingV2Glm52Nvfp4Sm107HighThroughput"
+)
+_DEP16 = dict(world_size=16, tp_size=16, moe_ep_size=16, moe_tp_size=1, enable_attention_dp=True)
+@pytest.mark.parametrize("mode", ["auto", "require"])
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/__init__.py
@@ -0,0 +1,7 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Rubin high-throughput target and its native operator namespace."""
+from tensorrt_llm._torch._experimental.modeling_v2._native import load_target_ops
+native_ops = load_target_ops(__name__)
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/__init__.py
@@ -0,0 +1,2 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` modified +81/-0
  - runtime: `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/__init__.py` added +7/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/__init__.py` added +2/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/attention/__init__.py` added +2/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/gemm/__init__.py` added +2/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/moe/__init__.py` added +2/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/kernels/spec/__init__.py` added +2/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21179 - [None][perf] GLM-5.3-Flash FP8 performance fixes on Hopper

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21179
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; associated commits `cde14b59af6f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +1047/-69, 1661 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +86/-9 (95 lines); hunks: -23,6 +23,7; -58,8 +59,9; symbols: _register_graph_layer, Glm5NextSchedule, __init__, touching `_register_graph_layer, Glm5NextSchedule, __init__`; `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +218/-0 (218 lines); hunks: -22,6 +22,7; -1347,6 +1348,7 @@ def attend(x, *args, reduce=True, **kwargs):; symbols: attend, test_packed_attention_splits_phases_and_reduces_once, test_indexer_topk_without_cute_dsl, test_breakable_graph_registry_keys_are_unique, touching `attend, test_packed_attention_splits_phases_and_reduces_once, test_indexer_topk_without_cute_dsl`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +86/-9 (95 lines); hunks: -23,6 +23,7; -58,8 +59,9; symbols: _register_graph_layer, Glm5NextSchedule, __init__
  - `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +218/-0 (218 lines); hunks: -22,6 +22,7; -1347,6 +1348,7 @@ def attend(x, *args, reduce=True, **kwargs):; symbols: attend, test_packed_attention_splits_phases_and_reduces_once, test_indexer_topk_without_cute_dsl, test_breakable_graph_registry_keys_are_unique
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_glm5_next.py
@@ -23,6 +23,7 @@
+import weakref
@@ -58,8 +59,9 @@
+from ..pyexecutor.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
-from ..utils import AuxStreamType
+from ..utils import AuxStreamType, get_model_extra_attrs
@@ -85,6 +87,20 @@
diff -- tests/unittest/_torch/modeling/test_glm5_next_contracts.py
@@ -22,6 +22,7 @@
+    Glm5NextMoE,
@@ -1347,6 +1348,7 @@ def attend(x, *args, reduce=True, **kwargs):
+        attention._forward_phases = MethodType(Glm5NextSparseAttention._forward_phases, attention)
@@ -1435,6 +1437,7 @@ def test_packed_attention_splits_phases_and_reduces_once(generation_phase, reduc
+    attention._forward_phases = MethodType(Glm5NextSparseAttention._forward_phases, attention)
@@ -1481,3 +1484,218 @@ def test_indexer_topk_without_cute_dsl(monkeypatch: pytest.MonkeyPatch) -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +86/-9
  - tests: `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +218/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22088 - [None][fix] Tighten GLM-5.3-Flash modeling_v2 routing and fused MTP step

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22088
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/weights.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/weights.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/routing.py` and 13 files; associated commits `e9b02254e004`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +554/-17, 758 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm5_next/_glm5_next_generic_calls.py` added +117/-0 (117 lines); hunks: -0,0 +1,117; symbols: is_entry_module, declared, stock_imports, audited_modules, touching `is_entry_module, declared, stock_imports`; `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_generic_calls_audit.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: _imports, f, test_stock_imports, _write_target, touching `_imports, f, test_stock_imports`; `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/test_glm53_flash_default_text_only.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_the_target_defines_the_admission_hook, test_media_is_refused_at_admission, test_a_payload_without_media_is_accepted, touching `test_the_target_defines_the_admission_hook, test_media_is_refused_at_admission, test_a_payload_without_media_is_accepted`; `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/test_glm53_flash_default_mtp_fused_text_only.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_the_target_defines_the_admission_hook, test_media_is_refused_at_admission, test_a_payload_without_media_is_accepted, touching `test_the_target_defines_the_admission_hook, test_media_is_refused_at_admission, test_a_payload_without_media_is_accepted`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm5_next/_glm5_next_generic_calls.py` added +117/-0 (117 lines); hunks: -0,0 +1,117; symbols: is_entry_module, declared, stock_imports, audited_modules
  - `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_generic_calls_audit.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: _imports, f, test_stock_imports, _write_target
  - `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/test_glm53_flash_default_text_only.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_the_target_defines_the_admission_hook, test_media_is_refused_at_admission, test_a_payload_without_media_is_accepted
  - `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/test_glm53_flash_default_mtp_fused_text_only.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_the_target_defines_the_admission_hook, test_media_is_refused_at_admission, test_a_payload_without_media_is_accepted
  - `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py` modified +43/-1 (44 lines); hunks: -9,6 +9,7; -109,6 +110,13 @@ def test_linear_mtp_eagle_routes_to_the_fused_target(mode,...; symbols: test_linear_mtp_eagle_routes_to_the_fused_target, test_other_deployments_route_to_the_split_target, test_flash_routes_with_or_without_the_multimodal_encoder
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm5_next/_glm5_next_generic_calls.py
@@ -0,0 +1,117 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The check that a GLM-5.3-Flash target module's ``UNCERTIFIED_GENERIC_CALLS`` names the stock code it runs.
+A target's generic path runs stock tensorrt_llm modules that no catalog entry certifies. Every module of the target
+that imports them lists them in ``UNCERTIFIED_GENERIC_CALLS``, so a dependency on stock code is visible and the list
+shrinks as entries replace stock calls. The check reads the source and imports nothing. Each target's test directory
diff -- tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_generic_calls_audit.py
@@ -0,0 +1,101 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The ``UNCERTIFIED_GENERIC_CALLS`` audit on source fixtures: what it counts as a stock import and which modules it
+audits."""
+import ast
+import textwrap
diff -- tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/test_glm53_flash_default_text_only.py
@@ -0,0 +1,51 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm5_next/_glm5_next_generic_calls.py` added +117/-0; `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_generic_calls_audit.py` added +101/-0; `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/test_glm53_flash_default_text_only.py` added +51/-0; `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/test_glm53_flash_default_mtp_fused_text_only.py` added +51/-0; `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py` modified +43/-1; `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/test_glm53_flash_default_uncertified_generic_calls.py` added +32/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/modeling.py` modified +27/-5
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm5_next/_glm5_next_generic_calls.py`, `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_generic_calls_audit.py`, `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default/test_glm53_flash_default_text_only.py`, `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused/test_glm53_flash_default_mtp_fused_text_only.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22082 - [None][feat] ModelingV2: GLM-5.3-Flash block-FP8 target for sm_10x tp4

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22082
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm5_next/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/README.md`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/checkpoint.py` and 101 files; associated commits `0cea16a32c71`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 104 files, +20372/-11, 20589 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/grouped_blockwise_gemm.py` added +2143/-0 (2143 lines); hunks: -0,0 +1,2143; symbols: _tma_gather4_load, Sm100GroupedBlockwiseGemmKernel, __call__, SharedStorage, touching `_tma_gather4_load, Sm100GroupedBlockwiseGemmKernel, __call__`; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/decodeMoe.cu` added +1072/-0 (1072 lines); hunks: -0,0 +1,1072; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py` added +834/-0 (834 lines); hunks: -0,0 +1,834; symbols: _Comm, __init__, allreduce, gather, touching `_Comm, __init__, allreduce`; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/mhcArBoundary.cu` added +753/-0 (753 lines); hunks: -0,0 +1,753.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/grouped_blockwise_gemm.py` added +2143/-0 (2143 lines); hunks: -0,0 +1,2143; symbols: _tma_gather4_load, Sm100GroupedBlockwiseGemmKernel, __call__, SharedStorage
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/decodeMoe.cu` added +1072/-0 (1072 lines); hunks: -0,0 +1,1072
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py` added +834/-0 (834 lines); hunks: -0,0 +1,834; symbols: _Comm, __init__, allreduce, gather
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/mhcArBoundary.cu` added +753/-0 (753 lines); hunks: -0,0 +1,753
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/mla.py` added +701/-0 (701 lines); hunks: -0,0 +1,701; symbols: MlaHeads, MlaWeights, load_mla, read_bf16
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/grouped_blockwise_gemm.py
@@ -0,0 +1,2143 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# The kernel body is adapted from tensorrt_llm/_torch/kernels/blackwell/blockwise_gemm/
+# blockwise_gemm.py, itself derived from the CUTLASS CuTe DSL blockwise GEMM example:
+#
diff -- tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/decodeMoe.cu
@@ -0,0 +1,1072 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py
@@ -0,0 +1,834 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/grouped_blockwise_gemm.py` added +2143/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/decodeMoe.cu` added +1072/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py` added +834/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/mhcArBoundary.cu` added +753/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/mla.py` added +701/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/mhc/mhc_fused_hc.py` added +672/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/comm/_mhc_ar_boundary_op_matrix.py` added +546/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/comm/_mhc_ar_boundary_op_matrix.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22621 - [None][feat] Run the GLM-5.3-Flash FP8 Modeling V2 target on sm_103

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22621
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/README.md`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/activation/silu_and_mul.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/compact_sparse_rows.py` and 67 files; associated commits `a3d08f369222`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 70 files, +151/-96, 865 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/README.md` modified +9/-9 (18 lines); hunks: -1,22 +1,22; -57,9 +57,9 @@ What differs from a standard deployment:; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/routing.py` modified +7/-6 (13 lines); hunks: -19,7 +19,7; -65,9 +65,9; symbols: fields, _fp8_refused, touching `fields, _fp8_refused`; `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py` modified +10/-3 (13 lines); hunks: -562,11 +562,18 @@ def test_other_checkpoints_do_not_reach_the_fp8_target(qua...; symbols: test_other_checkpoints_do_not_reach_the_fp8_target, test_fp8_on_sm103_routes_to_the_fp8_target, test_fp8_on_other_gpus_does_not_match, touching `test_other_checkpoints_do_not_reach_the_fp8_target, test_fp8_on_sm103_routes_to_the_fp8_target, test_fp8_on_other_gpus_does_not_match`; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/quantization/fp8_quantize_1x128.py` modified +5/-4 (9 lines); hunks: -75,7 +75,7 @@ class Fp8Quantize1x128(OpWrapper):; -97,8 +97,9 @@ class Fp8Quantize1x128(OpWrapper):; symbols: Fp8Quantize1x128, __call__, touching `Fp8Quantize1x128, __call__`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/README.md` modified +9/-9 (18 lines); hunks: -1,22 +1,22; -57,9 +57,9 @@ What differs from a standard deployment:
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/routing.py` modified +7/-6 (13 lines); hunks: -19,7 +19,7; -65,9 +65,9; symbols: fields, _fp8_refused
  - `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py` modified +10/-3 (13 lines); hunks: -562,11 +562,18 @@ def test_other_checkpoints_do_not_reach_the_fp8_target(qua...; symbols: test_other_checkpoints_do_not_reach_the_fp8_target, test_fp8_on_sm103_routes_to_the_fp8_target, test_fp8_on_other_gpus_does_not_match
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/quantization/fp8_quantize_1x128.py` modified +5/-4 (9 lines); hunks: -75,7 +75,7 @@ class Fp8Quantize1x128(OpWrapper):; -97,8 +97,9 @@ class Fp8Quantize1x128(OpWrapper):; symbols: Fp8Quantize1x128, __call__
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py` modified +2/-2 (4 lines); hunks: -1,6 +1,6; -683,7 +683,7 @@ def _normalize_top_config(config: PretrainedConfig, text: Pr...; symbols: _normalize_top_config, ModelingV2Glm53FlashFp8Sm10xTp4
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/README.md
@@ -1,22 +1,22 @@
-# GLM-5.3-Flash FP8 on 4x B200: deployment
+# GLM-5.3-Flash FP8 on 4x B200 / B300: deployment
-This target (`glm_5_3_flash_fp8__sm_10x__tp4`) serves the GLM-5.3-Flash FP8 checkpoint on one node of four
-B200 (sm_100) GPUs with tensor parallelism 4 and MTP-3 speculative decoding. Routing does not select it on
-sm_103 (B300 / GB300), where it has not run. Compared with a standard
+This target (`glm_5_3_flash_fp8__sm_10x__tp4`) serves the GLM-5.3-Flash FP8 checkpoint on four Blackwell GPUs of one
diff -- tensorrt_llm/_torch/modeling_v2/models/glm5_next/routing.py
@@ -19,7 +19,7 @@
-block-FP8 (``FP8_BLOCK_SCALES``) checkpoint on sm_100 with tensor parallelism 4
+block-FP8 (``FP8_BLOCK_SCALES``) checkpoint on sm_100 or sm_103 with tensor parallelism 4
@@ -65,9 +65,9 @@
-# The GPU architecture the block-FP8 target has run on: sm_100 (B200, GB200). It reads
-# the same config shape as the NVFP4 targets, and the geometry below.
-_FP8_SM = (10, 0)
diff -- tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py
@@ -562,11 +562,18 @@ def test_other_checkpoints_do_not_reach_the_fp8_target(quant_algo):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/README.md` modified +9/-9; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/routing.py` modified +7/-6; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/quantization/fp8_quantize_1x128.py` modified +5/-4; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py` modified +2/-2; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/activation/silu_and_mul.py` modified +2/-2; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/head_major.py` modified +2/-2
  - tests: `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py` modified +10/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm5_next/test_glm5_next_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21019 - [None][feat] ModelingV2: GLM-5.3-Flash-NVFP4 on sm_10x (B200, GB300), tp4 with MTP

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21019
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm5_next/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/comm.py`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/bindings.cpp`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/common.h` and 70 files; associated commits `92ccf9c48ee0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 83 files, +30997/-15, 18920 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/elementwise.cu` added +5288/-0 (5288 lines); `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/mla.cu` added +4114/-0 (4114 lines); `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/moe_fp4.cu` added +2872/-0 (2872 lines); `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/kda.cu` added +1859/-0 (1859 lines); hunks: -0,0 +1,1859.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/elementwise.cu` added +5288/-0 (5288 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/mla.cu` added +4114/-0 (4114 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/moe_fp4.cu` added +2872/-0 (2872 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/kda.cu` added +1859/-0 (1859 lines); hunks: -0,0 +1,1859
  - `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/kda_chunk_v3.cu` added +1454/-0 (1454 lines); hunks: -0,0 +1,1454; symbols: Stage
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/kda.cu
@@ -0,0 +1,1859 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/kda_chunk_v3.cu
@@ -0,0 +1,1454 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/gemv_pre.cu
@@ -0,0 +1,1053 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/elementwise.cu` added +5288/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/mla.cu` added +4114/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/moe_fp4.cu` added +2872/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/kda.cu` added +1859/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/kda_chunk_v3.cu` added +1454/-0; `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/gemv_pre.cu` added +1053/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/elementwise.cu`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/mla.cu`, `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4/csrc/kernels/moe_fp4.cu`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22651 - [None][feat] modeling_v2: route GLM-5.3-NVFP4 to the sm103 TP8 low-latency target

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22651
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/README.md`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`; associated commits `752e6b3753f8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +133/-7, 193 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` modified +72/-4 (76 lines); hunks: -188,10 +188,7 @@ def test_glm52_unsupported_kv_cache_does_not_match(_on_sm10...; -254,3 +251,74 @@ def test_glm52_high_throughput_declines_sm103() -> None:; symbols: test_glm52_unsupported_kv_cache_does_not_match, test_glm52_high_throughput_matches, test_glm52_high_throughput_declines_sm103, _stub_target, touching `test_glm52_unsupported_kv_cache_does_not_match, test_glm52_high_throughput_matches, test_glm52_high_throughput_declines_sm103`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py` modified +55/-3 (58 lines); hunks: -12,6 +12,7; -53,8 +54,54; symbols: _nvfp4_experts_mixed_precision, _nvfp4_with_bf16_mtp_layer, route, touching `_nvfp4_experts_mixed_precision, _nvfp4_with_bf16_mtp_layer, route`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/README.md` modified +6/-0 (6 lines); hunks: -12,5 +12,11 @@ composition (`layers.py`), the speculative worker (`spec_work....
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` modified +72/-4 (76 lines); hunks: -188,10 +188,7 @@ def test_glm52_unsupported_kv_cache_does_not_match(_on_sm10...; -254,3 +251,74 @@ def test_glm52_high_throughput_declines_sm103() -> None:; symbols: test_glm52_unsupported_kv_cache_does_not_match, test_glm52_high_throughput_matches, test_glm52_high_throughput_declines_sm103, _stub_target
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py` modified +55/-3 (58 lines); hunks: -12,6 +12,7; -53,8 +54,54; symbols: _nvfp4_experts_mixed_precision, _nvfp4_with_bf16_mtp_layer, route
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/README.md` modified +6/-0 (6 lines); hunks: -12,5 +12,11 @@ composition (`layers.py`), the speculative worker (`spec_work...
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py
@@ -188,10 +188,7 @@ def test_glm52_unsupported_kv_cache_does_not_match(_on_sm107, checkpoint_algo, d
-    module_name, class_name = _GLM52_HIGH_THROUGHPUT_TARGET.rsplit(".", 1)
-    stub = ModuleType(f"tensorrt_llm._torch.modeling_v2.{module_name}")
-    setattr(stub, class_name, type(class_name, (), {"__module__": stub.__name__}))
-    monkeypatch.setitem(sys.modules, stub.__name__, stub)
+    _stub_target(monkeypatch, _GLM52_HIGH_THROUGHPUT_TARGET)
@@ -254,3 +251,74 @@ def test_glm52_high_throughput_declines_sm103() -> None:
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py
@@ -12,6 +12,7 @@
+import re
@@ -53,8 +54,54 @@
+# Dense MLP projections a mixed-precision export may quantize in the layers before
+# the first MoE layer. The tp8 target's dense MLP fast path runs only on bf16
+# projections and leaves quantized ones to the built-in MLP.
+_DENSE_MLP_MODULES = frozenset(
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/README.md
@@ -12,5 +12,11 @@ composition (`layers.py`), the speculative worker (`spec_worker.py`), the step-l
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` modified +72/-4
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py` modified +55/-3; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/README.md` modified +6/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21847 - [None][fix] Acquire the GLM-5.2 routed MoE FC1 operand barriers at cluster scope

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21847
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/kernel_xc.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/ptx.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/__init__.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/__init__.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/test_modeling_v2_cute_dsl_routed_moe_xc_sync.py`; associated commits `5f70adef14ad`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +312/-24, 381 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/test_modeling_v2_cute_dsl_routed_moe_xc_sync.py` added +267/-0 (267 lines); hunks: -0,0 +1,267; symbols: kernel, _method, _calls, _callee, touching `kernel, _method, _calls`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/kernel_xc.py` modified +33/-7 (40 lines); hunks: -58,6 +58,7; -1181,7 +1182,19 @@ def _xc_mma_issuer(; symbols: _xc_mma_issuer, _xc_quantize_x, touching `_xc_mma_issuer, _xc_quantize_x`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/ptx.py` modified +0/-17 (17 lines); hunks: -719,23 +719,6 @@ def mbar_arrive_remote(cluster_addr: Int32, *, loc=None, ip...; symbols: mbar_arrive_remote, mbar_try_wait_cluster, ld_nc_v4_u32, touching `mbar_arrive_remote, mbar_try_wait_cluster, ld_nc_v4_u32`; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/__init__.py` added +7/-0 (7 lines); hunks: -0,0 +1,7.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/test_modeling_v2_cute_dsl_routed_moe_xc_sync.py` added +267/-0 (267 lines); hunks: -0,0 +1,267; symbols: kernel, _method, _calls, _callee
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/kernel_xc.py` modified +33/-7 (40 lines); hunks: -58,6 +58,7; -1181,7 +1182,19 @@ def _xc_mma_issuer(; symbols: _xc_mma_issuer, _xc_quantize_x
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/ptx.py` modified +0/-17 (17 lines); hunks: -719,23 +719,6 @@ def mbar_arrive_remote(cluster_addr: Int32, *, loc=None, ip...; symbols: mbar_arrive_remote, mbar_try_wait_cluster, ld_nc_v4_u32
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/__init__.py` added +7/-0 (7 lines); hunks: -0,0 +1,7
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/test_modeling_v2_cute_dsl_routed_moe_xc_sync.py
@@ -0,0 +1,267 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Source-level checks of the expert-cluster kernel's waits on the shared FC1 operand.
+The four CTAs of a cluster share the FC1 B operand. Each CTA quantizes one k-block of
+B and its scale factors into its own shared memory, arrives on its own ``b_mbar + kb``
+and pushes the block into every peer with ``cp.async.bulk.shared::cluster``
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/kernel_xc.py
@@ -58,6 +58,7 @@
+from cutlass.experimental import primitives as prims
@@ -1181,7 +1182,19 @@ def _xc_mma_issuer(
-                    cute.arch.mbarrier_wait(b_mbar + kb, 0)
+                    # the peers' bulk copies of B / SFB complete this barrier with a
+                    # cluster-scope release; the plain wait acquires at CTA scope and does
+                    # not order the async-proxy reads below. A relaxed cluster-scope wait
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/ptx.py
@@ -719,23 +719,6 @@ def mbar_arrive_remote(cluster_addr: Int32, *, loc=None, ip=None):
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/test_modeling_v2_cute_dsl_routed_moe_xc_sync.py` added +267/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/__init__.py` added +7/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/__init__.py` added +2/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/kernel_xc.py` modified +33/-7; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/routed_moe/ptx.py` modified +0/-17
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/test_modeling_v2_cute_dsl_routed_moe_xc_sync.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/__init__.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/moe/__init__.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22712 - [None][fix] Acquire cluster-scope routing barriers in the GLM-5.2 TEP4 fused top-k routing kernels

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22712
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_decode_topk_routing_rep.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide_rep.py`; associated commits `1eb2491eb66d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +76/-8, 148 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_decode_topk_routing_rep.py` modified +19/-2 (21 lines); hunks: -309,8 +309,17 @@ def fused_topk_routing_rep_kernel(; -438,8 +447,16 @@ def fused_topk_routing_rep_kernel(; symbols: fused_topk_routing_rep_kernel, touching `fused_topk_routing_rep_kernel`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push.py` modified +19/-2 (21 lines); hunks: -318,8 +318,17 @@ def fused_topk_routing_push_kernel(; -353,8 +362,16 @@ def fused_topk_routing_push_kernel(; symbols: fused_topk_routing_push_kernel, touching `fused_topk_routing_push_kernel`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide.py` modified +19/-2 (21 lines); hunks: -325,8 +325,17 @@ def fused_topk_routing_push_wide_kernel(; -369,8 +378,16 @@ def fused_topk_routing_push_wide_kernel(; symbols: fused_topk_routing_push_wide_kernel, touching `fused_topk_routing_push_wide_kernel`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide_rep.py` modified +19/-2 (21 lines); hunks: -226,8 +226,17 @@ def fused_topk_routing_push_wide_rep_kernel(; -353,8 +362,16 @@ def fused_topk_routing_push_wide_rep_kernel(; symbols: fused_topk_routing_push_wide_rep_kernel, touching `fused_topk_routing_push_wide_rep_kernel`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_decode_topk_routing_rep.py` modified +19/-2 (21 lines); hunks: -309,8 +309,17 @@ def fused_topk_routing_rep_kernel(; -438,8 +447,16 @@ def fused_topk_routing_rep_kernel(; symbols: fused_topk_routing_rep_kernel
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push.py` modified +19/-2 (21 lines); hunks: -318,8 +318,17 @@ def fused_topk_routing_push_kernel(; -353,8 +362,16 @@ def fused_topk_routing_push_kernel(; symbols: fused_topk_routing_push_kernel
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide.py` modified +19/-2 (21 lines); hunks: -325,8 +325,17 @@ def fused_topk_routing_push_wide_kernel(; -369,8 +378,16 @@ def fused_topk_routing_push_wide_kernel(; symbols: fused_topk_routing_push_wide_kernel
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide_rep.py` modified +19/-2 (21 lines); hunks: -226,8 +226,17 @@ def fused_topk_routing_push_wide_rep_kernel(; -353,8 +362,16 @@ def fused_topk_routing_push_wide_rep_kernel(; symbols: fused_topk_routing_push_wide_rep_kernel
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_decode_topk_routing_rep.py
@@ -309,8 +309,17 @@ def fused_topk_routing_rep_kernel(
-        while not prims.mbarrier_try_wait_parity(count_bar.subview(0), 0):
+        # The peers' st.async complete-tx releases at cluster scope; a CTA-scope
+        # acquire does not order the all_counts reads below after it. A relaxed
+        # cluster-scope wait plus an acquire fence restricted to shared::cluster does.
+        while not prims.mbarrier_try_wait_parity(
+            count_bar.subview(0),
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push.py
@@ -318,8 +318,17 @@ def fused_topk_routing_push_kernel(
-        while not prims.mbarrier_try_wait_parity(count_bar.subview(0), 0):
+        # The peers' st.async complete-tx releases at cluster scope; a CTA-scope
+        # acquire does not order the all_counts reads below after it. A relaxed
+        # cluster-scope wait plus an acquire fence restricted to shared::cluster does.
+        while not prims.mbarrier_try_wait_parity(
+            count_bar.subview(0),
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide.py
@@ -325,8 +325,17 @@ def fused_topk_routing_push_wide_kernel(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_decode_topk_routing_rep.py` modified +19/-2; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push.py` modified +19/-2; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide.py` modified +19/-2; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide_rep.py` modified +19/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_decode_topk_routing_rep.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/moe/moe_topk_routing_push_wide.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22787 - [https://nvbugs/7135756][fix] Raise the GLM-5.2 TEP4 MTP1 GSM8K difference limit from 1.2 to 2.0

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22787
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_accuracy.py`; associated commits `ce43a84faa7c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +17/-9, 53 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_accuracy.py` modified +17/-9 (26 lines); hunks: -93,6 +93,14 @@ class TestModelingV2Glm52Nvfp4Sm103Tep4(LlmapiAccuracyTestHar...; -107,16 +115,17 @@ def test_gsm8k_identity_vs_mtp1_and_acceptance(self) -> None:; symbols: TestModelingV2Glm52Nvfp4Sm103Tep4, test_gsm8k_identity_vs_mtp1_and_acceptance, touching `TestModelingV2Glm52Nvfp4Sm103Tep4, test_gsm8k_identity_vs_mtp1_and_acceptance`.
- Code diff details:
  - `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_accuracy.py` modified +17/-9 (26 lines); hunks: -93,6 +93,14 @@ class TestModelingV2Glm52Nvfp4Sm103Tep4(LlmapiAccuracyTestHar...; -107,16 +115,17 @@ def test_gsm8k_identity_vs_mtp1_and_acceptance(self) -> None:; symbols: TestModelingV2Glm52Nvfp4Sm103Tep4, test_gsm8k_identity_vs_mtp1_and_acceptance
- Key code excerpts:

```diff
diff -- tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_accuracy.py
@@ -93,6 +93,14 @@ class TestModelingV2Glm52Nvfp4Sm103Tep4(LlmapiAccuracyTestHarness):
+    # The limit on |mtp1 - identity| gsm8k. It is sized from the delta's own
+    # run-to-run spread, not from the stderr lm-eval prints. That stderr
+    # (~0.65) is the error over the question sample, and both legs answer the
+    # same 1319 questions. Over 34 B300 runs the identity score had sd 0.33,
+    # the mtp1 score sd 0.45, their correlation was -0.10, and the delta had
+    # mean +0.02 and sd 0.59. The limit is 3.4 sigma of the delta.
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_accuracy.py` modified +17/-9
- Risk and verification: The selected diff files include tests in `tests/integration/defs/accuracy/modeling_v2/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/test_accuracy.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21845 - [None][fix] Fix TMEM release ordering and cluster-scope mailbox waits in GLM-5.2 SM107 low-M split-K GEMMs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21845
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk_fused.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/gemm/test_modeling_v2_cute_dsl_low_m_splitk_sync.py`; associated commits `8e4da0c877ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +290/-4, 351 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/gemm/test_modeling_v2_cute_dsl_low_m_splitk_sync.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: _module, _method, _function, _calls, touching `_module, _method, _function`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk.py` modified +28/-1 (29 lines); hunks: -43,6 +43,7; -485,6 +486,25 @@ def _store_shared_remote_v4(; symbols: _store_shared_remote_v4, _mbarrier_wait_acquire_cluster, _lamport_current_buffer, mma_warp, touching `_store_shared_remote_v4, _mbarrier_wait_acquire_cluster, _lamport_current_buffer`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk_fused.py` modified +7/-3 (10 lines); hunks: -66,6 +66,7; -809,7 +810,8 @@ def epilog_fused(; symbols: epilog_fused, epilog_qtail, _store_qtail, touching `epilog_fused, epilog_qtail, _store_qtail`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/gemm/test_modeling_v2_cute_dsl_low_m_splitk_sync.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: _module, _method, _function, _calls
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk.py` modified +28/-1 (29 lines); hunks: -43,6 +43,7; -485,6 +486,25 @@ def _store_shared_remote_v4(; symbols: _store_shared_remote_v4, _mbarrier_wait_acquire_cluster, _lamport_current_buffer, mma_warp
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk_fused.py` modified +7/-3 (10 lines); hunks: -66,6 +66,7; -809,7 +810,8 @@ def epilog_fused(; symbols: epilog_fused, epilog_qtail, _store_qtail
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/gemm/test_modeling_v2_cute_dsl_low_m_splitk_sync.py
@@ -0,0 +1,255 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Source-level checks of the low-M split-K GEMMs' cross-warp and cross-CTA synchronization.
+Both orderings are requirements an accuracy test cannot pin down: a regression shows only
+when a warp is delayed at the wrong moment (the TMEM release) or when a peer CTA's payload is
+reordered against its barrier completion (the split-K mailbox and amax waits), and neither
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk.py
@@ -43,6 +43,7 @@
+from cutlass.experimental import primitives as prims
@@ -485,6 +486,25 @@ def _store_shared_remote_v4(
+@cute.jit
+def _mbarrier_wait_acquire_cluster(mbar_ptr: cute.Pointer, phase: cutlass.Constexpr[int]) -> None:
+    """Spin until ``phase`` of a local mbarrier completes and acquire the peers' payload at cluster scope.
+    ``cute.arch.mbarrier_wait`` acquires at CTA scope. A barrier completed by peer CTAs'
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk_fused.py
@@ -66,6 +66,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/gemm/test_modeling_v2_cute_dsl_low_m_splitk_sync.py` added +255/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk.py` modified +28/-1; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/gemm/_low_m_splitk_fused.py` modified +7/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/gemm/test_modeling_v2_cute_dsl_low_m_splitk_sync.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21846 - [None][fix] Fix TMEM release ordering and cluster-scope mailbox waits in GLM-5.2 TEP4 kernels

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21846
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_template.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/moe_prefill_shared_splitk.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/self_attn_indexer_pre_indexer_proj_m64_n160_k6144_tf32.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/tgv_gemm_dsl.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/gemm/test_modeling_v2_cute_dsl_tgv_gemm_sync.py` and 6 files; associated commits `8819e32f1b35`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +450/-8, 513 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/gemm/test_modeling_v2_cute_dsl_tgv_gemm_sync.py` added +260/-0 (260 lines); hunks: -0,0 +1,260; symbols: module, _method, _function, _calls, touching `module, _method, _function`; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/moe/test_modeling_v2_cute_dsl_moe_prefill_gg1_sync.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: _kernel, _statement_lists, _calls, _is_epilogue_barrier, touching `_kernel, _statement_lists, _calls`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/tgv_gemm_dsl.py` modified +22/-5 (27 lines); hunks: -63,6 +63,7; -956,10 +957,15 @@ def mma_warp(; symbols: WorkTileInfo, mma_warp, epilog_warp, touching `WorkTileInfo, mma_warp, epilog_warp`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/self_attn_indexer_pre_indexer_proj_m64_n160_k6144_tf32.py` modified +12/-1 (13 lines); hunks: -581,8 +581,19 @@ def _indexer_splitk_kernel(; symbols: _indexer_splitk_kernel, touching `_indexer_splitk_kernel`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/gemm/test_modeling_v2_cute_dsl_tgv_gemm_sync.py` added +260/-0 (260 lines); hunks: -0,0 +1,260; symbols: module, _method, _function, _calls
  - `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/moe/test_modeling_v2_cute_dsl_moe_prefill_gg1_sync.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: _kernel, _statement_lists, _calls, _is_epilogue_barrier
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/tgv_gemm_dsl.py` modified +22/-5 (27 lines); hunks: -63,6 +63,7; -956,10 +957,15 @@ def mma_warp(; symbols: WorkTileInfo, mma_warp, epilog_warp
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/self_attn_indexer_pre_indexer_proj_m64_n160_k6144_tf32.py` modified +12/-1 (13 lines); hunks: -581,8 +581,19 @@ def _indexer_splitk_kernel(; symbols: _indexer_splitk_kernel
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_template.py` modified +11/-1 (12 lines); hunks: -667,8 +667,18 @@ def kernel(; symbols: kernel
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/gemm/test_modeling_v2_cute_dsl_tgv_gemm_sync.py
@@ -0,0 +1,260 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Source-level checks of the TGV GEMM's two cross-warp synchronization protocols.
+Both are ordering requirements that an accuracy test cannot pin down: a regression
+shows only when a warp is delayed at the wrong moment (the TMEM release) or when a
+peer CTA's payload is reordered against its barrier completion (the split-K mailbox
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/moe/test_modeling_v2_cute_dsl_moe_prefill_gg1_sync.py
@@ -0,0 +1,130 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Source-level check that the prefill grouped GEMM drains its last TMA store before exit.
+Inside the epilogue's persistent loop the issuing warp follows each TMA store with
+``cp_async_bulk_wait_group(epi_stages - 1, read=True)``, which leaves the newest store
+still reading its shared-memory source. Nothing in the accuracy tests can tell whether
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/tgv_gemm_dsl.py
@@ -63,6 +63,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/gemm/test_modeling_v2_cute_dsl_tgv_gemm_sync.py` added +260/-0; `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/moe/test_modeling_v2_cute_dsl_moe_prefill_gg1_sync.py` added +130/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/tgv_gemm_dsl.py` modified +22/-5; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/self_attn_indexer_pre_indexer_proj_m64_n160_k6144_tf32.py` modified +12/-1; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_template.py` modified +11/-1; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/moe_prefill_shared_splitk.py` modified +11/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/gemm/test_modeling_v2_cute_dsl_tgv_gemm_sync.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/moe/test_modeling_v2_cute_dsl_moe_prefill_gg1_sync.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22713 - [None][fix] Acquire the cluster-scope split-K mailbox barrier in the GLM-5.2 TEP4 MXF8 projection GEMM

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22713
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_mxf8_template.py`; associated commits `86c6a821aa23`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +11/-1, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_mxf8_template.py` modified +11/-1 (12 lines); hunks: -711,8 +711,18 @@ def kernel(; symbols: kernel, touching `kernel`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_mxf8_template.py` modified +11/-1 (12 lines); hunks: -711,8 +711,18 @@ def kernel(; symbols: kernel
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_mxf8_template.py
@@ -711,8 +711,18 @@ def kernel(
-                while not prims.mbarrier_try_wait_parity(reduce_full, 0):
+                # The peers' st.async complete-tx releases at cluster scope; a CTA-scope
+                # acquire does not order the mailbox reads below after it. A relaxed
+                # cluster-scope wait followed by an acquire fence restricted to shared::cluster
+                # orders them without the L1 invalidation an acquire-qualified try_wait incurs.
+                while not prims.mbarrier_try_wait_parity(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_mxf8_template.py` modified +11/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/gemm/_projection_tcgen05_mxf8_template.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23370 - [None][test] Add GLM-5.3-Flash NVFP4 AgentX and FP8 ModelingV2 GB300 perf-sanity cases

- Status/date: merged / 2026-12-07T09:23:39Z

The first-parent trace found `fd110456f13f` through the two GLM perf-sanity recipes. The full diff covers four files and 333 lines (+271/−1). It schedules recurring performance checks for two existing ModelingV2 targets on four GB300 GPUs. [PR and full diff](https://github.com/NVIDIA/TensorRT-LLM/pull/23370/files)

| Target | Workload and routing |
| --- | --- |
| NVFP4 AgentX | Three streaming replay jobs. At concurrency 1 the experts use MoE TP4. At 16 and 32 they use MoE EP4. Attention stays TP4 throughout. The jobs reuse a BF16 latent cache across up to three turns with 128-token pages and KV pool rebalancing disabled. Each lane warms three requests, then measures a 3,600-second replay window. |
| Block-FP8 | One text-only server uses TP4 for attention and experts, with an FP8 KV cache and block reuse disabled. OpenAI clients request 13,312 input / 33 output tokens at concurrency 64, 32, 8 and 1. The separate warmup test records cold-start time. |

All four server configurations require ModelingV2 and set `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=2.384` with three MTP drafts. The following client settings are from the AgentX recipe. The harness takes each turn’s output length from the trace. [NVFP4 recipe](https://github.com/NVIDIA/TensorRT-LLM/blob/fd110456f13f93283ba25a3d2d2b230487562249/tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_nvfp4_agentx_grace_blackwell.yaml) · [FP8 recipe](https://github.com/NVIDIA/TensorRT-LLM/blob/fd110456f13f93283ba25a3d2d2b230487562249/tests/scripts/perf-sanity/aggregated/gb300_glm53_flash_fp8_grace_blackwell.yaml)

```yaml
    benchmark_client: agentx
    dataset_file: semianalysis_cc_traces_weka_062126
    client_env_var: AGENTX_MAX_CTX=996579 AGENTX_DURATION=3600 AGENTX_WARMUP_PER_LANE=3 AGENTX_TIMEOUT_GRACE=5400
```

The test list sends FP8 to both `test_e2e` and `test_warmup`. Jenkins schedules three AgentX shards so each long replay runs separately once per four post-merge builds. The FP8 target admits MoE TP4 with FP8 KV, while the NVFP4 TP4 target admits both expert layouts with BF16 KV. The performance harness permits missing acceptance-length telemetry for AgentX when the server forces the accepted count. These jobs track performance under controlled speculation. Claims about natural MTP acceptance or speedup need a separate run. [Test list](https://github.com/NVIDIA/TensorRT-LLM/blob/fd110456f13f93283ba25a3d2d2b230487562249/tests/integration/test_lists/test-db/l0_gb300_multi_gpus_perf_sanity.yml) · [Jenkins scheduling](https://github.com/NVIDIA/TensorRT-LLM/blob/fd110456f13f93283ba25a3d2d2b230487562249/jenkins/L0_Test.groovy) · [Routing predicates](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/glm5_next/routing.py) · [Performance harness](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/perf/test_perf_sanity.py#L6211-L6244)

### PR #22499 - [TRTLLM-14889][feat] Qualify GLM-5 (DSA + FP8 block-scale MoE) on SM90 for MX

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22499
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/pyexecutor/test_model_loader_mx_glm5.py`; associated commits `da86c41fbb0b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +2028/-95, 2620 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/pyexecutor/test_model_loader_mx_glm5.py` added +1212/-0 (1212 lines); hunks: -0,0 +1,1212; symbols: _UnqualifiedGlmMoeDsaForCausalLM, _hf_config, _quant_config, _sparse_attention_config, touching `_UnqualifiedGlmMoeDsaForCausalLM, _hf_config, _quant_config`; `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py` modified +41/-9 (50 lines); hunks: -29,6 +29,7; -160,21 +161,23 @@ def _with_fp8_block_scale_weights(; symbols: _with_fp8_block_scale_weights, name, touching `_with_fp8_block_scale_weights, name`; `tensorrt_llm/_torch/weight_sharing/post_transform_profiles.py` modified +88/-0 (88 lines); hunks: -101,6 +101,31; -163,6 +188,52 @@ def _realized_sliding_window(model: nn.Module) -> str | None:; symbols: _realized_sliding_window, _realized_dsa_indexers, _realized_dsa_indexer_sharing, _realized_dsa_indexer_projection_dtype, touching `_realized_sliding_window, _realized_dsa_indexers, _realized_dsa_indexer_sharing`; `tensorrt_llm/_torch/weight_sharing/__init__.py` modified +2/-0 (2 lines); hunks: -20,6 +20,7; -75,6 +76,7.
- Code diff details:
  - `tests/unittest/_torch/pyexecutor/test_model_loader_mx_glm5.py` added +1212/-0 (1212 lines); hunks: -0,0 +1,1212; symbols: _UnqualifiedGlmMoeDsaForCausalLM, _hf_config, _quant_config, _sparse_attention_config
  - `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py` modified +41/-9 (50 lines); hunks: -29,6 +29,7; -160,21 +161,23 @@ def _with_fp8_block_scale_weights(; symbols: _with_fp8_block_scale_weights, name
  - `tensorrt_llm/_torch/weight_sharing/post_transform_profiles.py` modified +88/-0 (88 lines); hunks: -101,6 +101,31; -163,6 +188,52 @@ def _realized_sliding_window(model: nn.Module) -> str | None:; symbols: _realized_sliding_window, _realized_dsa_indexers, _realized_dsa_indexer_sharing, _realized_dsa_indexer_projection_dtype
  - `tensorrt_llm/_torch/weight_sharing/__init__.py` modified +2/-0 (2 lines); hunks: -20,6 +20,7; -75,6 +76,7
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/pyexecutor/test_model_loader_mx_glm5.py
@@ -0,0 +1,1212 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py
@@ -29,6 +29,7 @@
+    GLM5_DSA_FP8_BLOCK_SM90_POST_TRANSFORM_LAYOUT_ABI_V1,
@@ -160,21 +161,23 @@ def _with_fp8_block_scale_weights(
-    """Admit FP8 block-scale (128x128) weights to an unquantized dense row.
+    """Admit FP8 block-scale (128x128) weights to an unquantized row.
-    repack the scales in transform_weights(). Each FP8 row therefore pins the
-    SM versions whose layout its transform-layout ABI describes. It also
diff -- tensorrt_llm/_torch/weight_sharing/post_transform_profiles.py
@@ -101,6 +101,31 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/pyexecutor/test_model_loader_mx_glm5.py` added +1212/-0
  - runtime: `tensorrt_llm/_torch/models/checkpoints/mx/model_loading.py` modified +41/-9; `tensorrt_llm/_torch/weight_sharing/post_transform_profiles.py` modified +88/-0; `tensorrt_llm/_torch/weight_sharing/__init__.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/pyexecutor/test_model_loader_mx_glm5.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23608 - [TRTLLM-18573][fix] Restore GLM-5.2 NVFP4 high-throughput warmup

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23608
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/attention/backend.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/moe/megamoe.py`; associated commits `220e99dd9a2c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +98/-35, 349 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/attention/backend.py` modified +16/-6 (22 lines); hunks: -12,6 +12,9; -246,8 +249,14 @@ def sparse_attn_predict(; symbols: sparse_attn_predict, touching `sparse_attn_predict`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py` modified +2/-0 (2 lines); hunks: -134,6 +134,8 @@ class ModelingV2Glm52Nvfp4Sm107HighThroughput(; symbols: ModelingV2Glm52Nvfp4Sm107HighThroughput, touching `ModelingV2Glm52Nvfp4Sm107HighThroughput`; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/moe/megamoe.py` modified +2/-0 (2 lines); hunks: -16,6 +16,7; -322,6 +323,7 @@ def _run_moe(self, **kwargs):; symbols: _run_moe, touching `_run_moe`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/attention/backend.py` modified +16/-6 (22 lines); hunks: -12,6 +12,9; -246,8 +249,14 @@ def sparse_attn_predict(; symbols: sparse_attn_predict
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py` modified +2/-0 (2 lines); hunks: -134,6 +134,8 @@ class ModelingV2Glm52Nvfp4Sm107HighThroughput(; symbols: ModelingV2Glm52Nvfp4Sm107HighThroughput
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/moe/megamoe.py` modified +2/-0 (2 lines); hunks: -16,6 +16,7; -322,6 +323,7 @@ def _run_moe(self, **kwargs):; symbols: _run_moe
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/attention/backend.py
@@ -12,6 +12,9 @@
+from tensorrt_llm._torch.attention.backends.fmha.prims_ts_dsa_sparse_mla import (
+    prims_ts_reads_nvfp4_mla_records,
+)
@@ -246,8 +249,14 @@ def sparse_attn_predict(
+        gather_nvfp4 = (
+            kv_cache_dtype == tensorrt_llm.bindings.DataType.NVFP4
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py
@@ -134,6 +134,8 @@ class ModelingV2Glm52Nvfp4Sm107HighThroughput(
+    # The owner-worklist gather consumes 320-byte residual KV rows.
+    prefers_nvfp4_mla_residual_layout = True
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/moe/megamoe.py
@@ -16,6 +16,7 @@
+    _MEGAMOE_PRIMED_LADDERS,
@@ -322,6 +323,7 @@ def _run_moe(self, **kwargs):
+                    primed_ladders=_MEGAMOE_PRIMED_LADDERS,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/attention/backend.py` modified +16/-6; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py` modified +2/-0; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/moe/megamoe.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/attention/backend.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/ops/moe/megamoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23479 - [None][feat] Support BF16 weight loading and allow_partial_loading in Glm5Next

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23479
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_glm5_next.py`, `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py`, `tests/unittest/_torch/modeling/test_glm5_next_contracts.py`; associated commits `52cf057266a6`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +743/-48, 979 patch lines available.

- `tensorrt_llm/_torch/models/modeling_glm5_next.py` modified +280/-43 (323 lines); hunks: -56,7 +56,7; -640,20 +640,83 @@ def requires_kv_cache_manager_v2(pretrained_config: Any =...; symbols: requires_kv_cache_manager_v2, _load_device, pre_reload_weights, post_load_weights
- `tensorrt_llm/_torch/models/modeling_glm5_next_vision.py` modified +46/-5 (51 lines); hunks: -345,6 +345,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; -353,6 +354,10 @@ def __init__(self, model_config: ModelConfig[PretrainedConf...; symbols: __init__, project_merged, _refresh_downsample_weight, post_load_weights
- `tests/unittest/_torch/modeling/test_glm5_next_contracts.py` modified +417/-0 (417 lines); hunks: -1895,3 +1895,420 @@ def set_batch(num_tokens, seed):; symbols: set_batch, test_glm5_next_bf16_and_partial_loading, _FakeKDA, __init__

```diff
diff -- tensorrt_llm/_torch/models/modeling_glm5_next.py
@@ -56,7 +56,7 @@
-from ..modules.linear import Linear, TensorParallelMode
+from ..modules.linear import Linear, NVFP4LinearMethod, TensorParallelMode
@@ -640,20 +640,83 @@ def requires_kv_cache_manager_v2(pretrained_config: Any = None) -> bool:
+    def _load_device(self) -> torch.device:
+        return torch.device("cuda", torch.cuda.current_device())
+    def pre_reload_weights(self) -> None:
diff -- tensorrt_llm/_torch/models/modeling_glm5_next_vision.py
@@ -345,6 +345,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
+        local_context_dim = context_dim // mapping.tp_size
@@ -353,6 +354,10 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
+            fused_weight_shard_indices_mapping={
+                "gate": (0, local_context_dim),
+                "up": (local_context_dim, local_context_dim),
+            },
diff -- tests/unittest/_torch/modeling/test_glm5_next_contracts.py
@@ -1895,3 +1895,420 @@ def set_batch(num_tokens, seed):
```

### PR #24355 - [#24354][fix] Respect FORCE_DETERMINISTIC when routing GLM-5.2 on B300

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24355
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py`, `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py`; associated commits `227bb83c38f9`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +7/-0, 21 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py` modified +5/-0 (5 lines); hunks: -424,6 +424,11 @@ def route(; symbols: route
- `tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py` modified +2/-0 (2 lines); hunks: -1011,6 +1011,8 @@ def test_tep4_requires_indexer_schedule(; symbols: test_tep4_requires_indexer_schedule

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py
@@ -424,6 +424,11 @@ def route(
+            if model_config.moe_disable_finalize_fusion:
+                raise NoTarget(
+                    "ModelingV2Glm52Nvfp4Sm103Tep4 requires the fused MoE finalize "
+                    "(moe_disable_finalize_fusion / FORCE_DETERMINISTIC is not supported)"
+                )
diff -- tests/unittest/_torch/modeling_v2/models/glm_moe_dsa/test_routing.py
@@ -1011,6 +1011,8 @@ def test_tep4_requires_indexer_schedule(
+        model_config.moe_disable_finalize_fusion = True
+        assert modeling_v2_resolve(model_config, _llm_args("auto")) is None
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
