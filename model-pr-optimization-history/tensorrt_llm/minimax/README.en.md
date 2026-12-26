# TensorRT-LLM MiniMax M2/M3 Series Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.cu` | [#12163](https://github.com/NVIDIA/TensorRT-LLM/pull/12163) |
| `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.h` | [#12163](https://github.com/NVIDIA/TensorRT-LLM/pull/12163) |
| `cpp/tensorrt_llm/kernels/minimaxM3/attnC1.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/attnC1.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/attnMega.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/attnMega.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/draftStep.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/draftStep.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/fusedDecodeAttn.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/fusedDecodeAttn.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/msaKvUpdate.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/msaKvUpdate.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/producerPw.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/producerPw.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/routerGemv.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306), [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3/routerGemv.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306), [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3/sampledAccept.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/sampledAccept.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/selectLong.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/selectLong.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/shardAccept.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/shardAccept.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/sparseDecodeLc.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/sparseDecodeLc.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/specTail.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306), [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3/specTail.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/stepInputsScatter.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/stepInputsScatter.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/targetHead.cu` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3/targetHead.h` | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) |
| `cpp/tensorrt_llm/kernels/minimaxM3Fp8IndexerKernel.cu` | [#17318](https://github.com/NVIDIA/TensorRT-LLM/pull/17318) |
| `cpp/tensorrt_llm/kernels/minimaxM3Fp8IndexerKernel.h` | [#17318](https://github.com/NVIDIA/TensorRT-LLM/pull/17318) |
| `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu` | [#17236](https://github.com/NVIDIA/TensorRT-LLM/pull/17236), [#18154](https://github.com/NVIDIA/TensorRT-LLM/pull/18154) |
| `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.h` | [#17236](https://github.com/NVIDIA/TensorRT-LLM/pull/17236) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/drafterRopeFp8Kv.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/drafterRopeFp8Kv.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/foldTail.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/foldTail.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/fullCtxReduce.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/fullCtxReduce.cuh` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/fullCtxReduce.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/producerPw.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/producerPw.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/sampledAccept.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/sampledAccept.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/siluAndMul.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/siluAndMul.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/specOffsets.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/specOffsets.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/stepPrologue.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/stepPrologue.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/swigluOai.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107/swigluOai.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/denseQkNormRopeFp8.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/denseQkNormRopeFp8.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/draftStep.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/draftStep.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/foldTail.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/foldTail.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/fullCtxReduce.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/fullCtxReduce.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/sampledAccept.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/sampledAccept.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/selectLong2.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623), [#22263](https://github.com/NVIDIA/TensorRT-LLM/pull/22263) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/selectLong2.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/denseQkNormRopeFp8.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/denseQkNormRopeFp8.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/draftStep.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/draftStep.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/sampledAccept.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/sampledAccept.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/selectLong2.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623), [#22263](https://github.com/NVIDIA/TensorRT-LLM/pull/22263) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/selectLong2.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/sparseDecodeLc4.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/sparseDecodeLc4.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp8/draftStep.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp8/draftStep.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp8/sampledAccept.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp8/sampledAccept.h` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp8/sparseDecodeLc8m.cu` | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) |
| ... | 2354 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f) on 2026-12-26
- Git-traced PRs: 98
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 98
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-01-14 | [#10532](https://github.com/NVIDIA/TensorRT-LLM/pull/10532) | merged | [None][feat] MiniMax M2 support | `tensorrt_llm/_torch/models/modeling_minimaxm2.py` |
| 2026-03-17 | [#12182](https://github.com/NVIDIA/TensorRT-LLM/pull/12182) | merged | [https://nvbugs/5879588][fix] fix MiniMax model loading bugs | `tensorrt_llm/_torch/models/modeling_minimaxm2.py` |
| 2026-04-20 | [#12163](https://github.com/NVIDIA/TensorRT-LLM/pull/12163) | merged | [None][feat] Minimax RMS norm optimization | `tensorrt_llm/_torch/models/modeling_minimaxm2.py`, `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.cu`, `tests/microbenchmarks/minimax_all_reduce.py` |
| 2026-05-28 | [#14314](https://github.com/NVIDIA/TensorRT-LLM/pull/14314) | merged | [TRTLLM-12762][fix] Enable multi-node TP for MiniMax-M2 | `tensorrt_llm/_torch/models/modeling_minimaxm2.py` |
| 2026-06-19 | [#15292](https://github.com/NVIDIA/TensorRT-LLM/pull/15292) | merged | [None][feat] BREAKING: Add MiniMax-M3 PyTorch backend bring-up with API changes | `tests/unittest/_torch/models/test_minimax_m3_vl.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-06-26 | [#15587](https://github.com/NVIDIA/TensorRT-LLM/pull/15587) | merged | [None][doc] Add deploy guide for Minimax M3 | `examples/configs/curated/minimax-m3-throughput.yaml`, `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` |
| 2026-07-01 | [#15687](https://github.com/NVIDIA/TensorRT-LLM/pull/15687) | merged | [TRTLLM-13458][feat] Support Minimax M3 MXFP8 checkpoint | `examples/configs/curated/minimax-m3-throughput.yaml`, `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `tensorrt_llm/_torch/modules/fused_moe/routing.py` |
| 2026-07-03 | [#15857](https://github.com/NVIDIA/TensorRT-LLM/pull/15857) | merged | [TRTLLM-13458][feat] Support Minimax M3 NVFP4 checkpoint | `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-07-06 | [#15937](https://github.com/NVIDIA/TensorRT-LLM/pull/15937) | merged | [TRTLLM-13973][fix] Restrict MiniMax M3 dense SDPA backends | `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-07-07 | [#15923](https://github.com/NVIDIA/TensorRT-LLM/pull/15923) | merged | [TRTLLM-13968][fix] Enable MiniMax M3 piecewise CUDA graphs | `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-07-22 | [#16291](https://github.com/NVIDIA/TensorRT-LLM/pull/16291) | merged | [TRTLLM-14019][feat] Add MiniMax-M3 MSA sparse attention backend [revised] | `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-07-22 | [#16468](https://github.com/NVIDIA/TensorRT-LLM/pull/16468) | merged | [TRTLLM-14255][fix] migrate MiniMax M3 to loader v2 for TP8 support | `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py`, `tensorrt_llm/_torch/models/checkpoints/hf/minimaxm3_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-07-22 | [#16696](https://github.com/NVIDIA/TensorRT-LLM/pull/16696) | merged | [None][feat] Add BaseMultimodalDummyInputsBuilder to minimaxm3_vl | `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` |
| 2026-07-23 | [#16017](https://github.com/NVIDIA/TensorRT-LLM/pull/16017) | merged | [TRTLLM-13969][feat] Support MiniMax M3 for Disaggregated Serving | `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py`, `tensorrt_llm/_torch/disaggregation/native/mixers/attention/peer.py`, `tensorrt_llm/_torch/disaggregation/native/peer.py` |
| 2026-07-29 | [#16859](https://github.com/NVIDIA/TensorRT-LLM/pull/16859) | merged | [None][perf] Fuse MiniMax-M3 MoE routing | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_step3p7.py`, `tensorrt_llm/_torch/modules/fused_moe/routing.py` |
| 2026-07-29 | [#16904](https://github.com/NVIDIA/TensorRT-LLM/pull/16904) | merged | [None][perf] Fuse index-q/index-k projections in MinimaxM3 | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-08-07 | [#17360](https://github.com/NVIDIA/TensorRT-LLM/pull/17360) | merged | [None][feat] Default MiniMax M2 to KV cache manager V2 | `tensorrt_llm/_torch/models/modeling_minimaxm2.py` |
| 2026-08-18 | [#17565](https://github.com/NVIDIA/TensorRT-LLM/pull/17565) | merged | [https://nvbugs/6373561][fix] Fix minimax M3 E2E test | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-08-23 | [#17236](https://github.com/NVIDIA/TensorRT-LLM/pull/17236) | merged | [None][perf] Optimize MiniMax-M3 MSA block selection | `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu`, `cpp/tensorrt_llm/thop/minimaxM3SelectBlocksOp.cpp`, `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.h` |
| 2026-08-24 | [#17318](https://github.com/NVIDIA/TensorRT-LLM/pull/17318) | merged | [None][perf] Use FP8 MiniMax-M3 MSA indexer QK | `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_indexer.py` |
| 2026-08-26 | [#17842](https://github.com/NVIDIA/TensorRT-LLM/pull/17842) | merged | [None][feat] Add the ported MiniMax-M3 decode kernels ahead of their wiring | `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/minimax_m3_index_decode_score.py`, `tests/unittest/_torch/attention/sparse/test_minimax_m3_index_decode_score.py`, `tests/microbenchmarks/minimax_m3_index_decode_score.py` |
| 2026-08-27 | [#18154](https://github.com/NVIDIA/TensorRT-LLM/pull/18154) | merged | [None][perf] Histogram top-k for MiniMax-M3 block selector | `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu` |
| 2026-08-31 | [#18416](https://github.com/NVIDIA/TensorRT-LLM/pull/18416) | merged | [None][test] Add MiniMax-M3 disaggregated perf recipes to QA multi-node list | `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` |
| 2026-09-01 | [#17238](https://github.com/NVIDIA/TensorRT-LLM/pull/17238) | merged | [None][perf] Optimize MiniMax-M3 MXFP8 GEMMs | `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` |
| 2026-09-01 | [#18466](https://github.com/NVIDIA/TensorRT-LLM/pull/18466) | merged | [None][fix] Support MiniMax-M3 vision meta init | `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`, `tests/unittest/_torch/models/test_minimax_m3_vl.py` |
| 2026-09-04 | [#17374](https://github.com/NVIDIA/TensorRT-LLM/pull/17374) | merged | [None][fix] Use HND mapping for MiniMax-M3 MSA KV cache | `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py`, `tensorrt_llm/_torch/attention_backend/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/disaggregation/resource/page.py` |
| 2026-09-12 | [#18611](https://github.com/NVIDIA/TensorRT-LLM/pull/18611) | merged | [None][perf] Wire in custom decode kernels for MinimaxM3 | `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`, `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py` |
| 2026-09-12 | [#18733](https://github.com/NVIDIA/TensorRT-LLM/pull/18733) | merged | [TRTLLM-16194][feat] Add MiniMax H3 support | `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py`, `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py`, `tensorrt_llm/_torch/visual_gen/models/minimax_h3/packing.py` |
| 2026-09-14 | [#18872](https://github.com/NVIDIA/TensorRT-LLM/pull/18872) | merged | [TRTLLM-14093][feat] Eagle3 support for MiniMax-M3 | `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` |
| 2026-09-15 | [#18614](https://github.com/NVIDIA/TensorRT-LLM/pull/18614) | merged | [None][perf] Fuse MiniMax-M3 MSA per-layer KV-cache writes into one kernel | `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py`, `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` |
| 2026-09-16 | [#18605](https://github.com/NVIDIA/TensorRT-LLM/pull/18605) | merged | [None][feat] Support MiniMax-M3 in MegaMoE CuTeDSL | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-09-16 | [#19298](https://github.com/NVIDIA/TensorRT-LLM/pull/19298) | merged | [None][fix] Align MiniMax-M3 composition test fixtures with MoE interfaces | `tests/unittest/_torch/models/test_minimax_m3.py` |
| 2026-09-18 | [#18205](https://github.com/NVIDIA/TensorRT-LLM/pull/18205) | merged | [None][perf] Fuse MiniMax-M3 QKV and index projection | `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_horizontal_producer.py` |
| 2026-09-21 | [#19288](https://github.com/NVIDIA/TensorRT-LLM/pull/19288) | merged | [None][test] Cover MiniMax-M3 C++ NIXL bounce | `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` |
| 2026-09-23 | [#19423](https://github.com/NVIDIA/TensorRT-LLM/pull/19423) | merged | [None][perf] Extend MiniMax-M3 piecewise CUDA graphs coverage | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/multi_gpu/test_minimax_m3_piecewise.py` |
| 2026-09-26 | [#19422](https://github.com/NVIDIA/TensorRT-LLM/pull/19422) | merged | [None][perf] Add MiniMax-M3 NVFP4 KV cache support | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` |
| 2026-09-29 | [#19113](https://github.com/NVIDIA/TensorRT-LLM/pull/19113) | merged | [None][fix] Guard MiniMax-M3 FP8 indexer against padded -1 cache slots | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` |
| 2026-10-05 | [#19768](https://github.com/NVIDIA/TensorRT-LLM/pull/19768) | merged | [None][perf] reuse MiniMax-M3 NVFP4 query-length buffer | `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` |
| 2026-10-06 | [#19731](https://github.com/NVIDIA/TensorRT-LLM/pull/19731) | merged | [None][perf] MiniMax-M3: native P128 draft KV view for the NVFP4 hybrid cache | `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` |
| 2026-10-06 | [#19613](https://github.com/NVIDIA/TensorRT-LLM/pull/19613) | merged | [None][perf] Allow prefix-tokenization cache for MiniMax-M3 text-only prompts | `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` |
| 2026-10-06 | [#19657](https://github.com/NVIDIA/TensorRT-LLM/pull/19657) | merged | [TRTLLM-16670][feat] Add MiniMax H3 ref2va mode support | `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py`, `examples/visual_gen/models/minimax_h3.py`, `examples/visual_gen/configs/minimax-h3-ref2va-bf16-1gpu.yaml` |
| 2026-10-12 | [#20076](https://github.com/NVIDIA/TensorRT-LLM/pull/20076) | merged | [None][test] Update MiniMax M3 EAGLE3 draft model directory | `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` |
| 2026-10-14 | [#19974](https://github.com/NVIDIA/TensorRT-LLM/pull/19974) | merged | [None][perf] MiniMax-M3: remove the host overhead that made NVFP4 KV slower than FP8 | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` |
| 2026-10-16 | [#20159](https://github.com/NVIDIA/TensorRT-LLM/pull/20159) | merged | [TRTLLM-16992][perf] Use paged attention for MiniMax-M3 dense layers | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` |
| 2026-10-18 | [#20163](https://github.com/NVIDIA/TensorRT-LLM/pull/20163) | merged | [None][test] Kimi-K3 and MiniMax-M3 AgentX perf-sanity cases, AgentX single-phase lanes, drop gpt-oss | `tests/scripts/perf-sanity/aggregated/gb300_minimax_m3_fp4_agentx_grace_blackwell.yaml` |
| 2026-10-21 | [#20699](https://github.com/NVIDIA/TensorRT-LLM/pull/20699) | merged | [None][perf] MiniMax-M3: BF16-split tensor-core router GEMM | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-10-22 | [#19975](https://github.com/NVIDIA/TensorRT-LLM/pull/19975) | merged | [None][perf] MiniMax-M3: parallelize MSA indexer scoring over cached prefix dimension | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` |
| 2026-10-23 | [#20167](https://github.com/NVIDIA/TensorRT-LLM/pull/20167) | merged | [None][feat] Enable MiniMax-M3 on Rubin (SM107): NVFP4 KV exemption and 128-token paged FMHA kernels | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` |
| 2026-10-24 | [#20626](https://github.com/NVIDIA/TensorRT-LLM/pull/20626) | merged | [https://nvbugs/6963167][fix] MiniMax-M3 VL: serve-rendered prompts, video token counts, speculative decoding and KV reuse on multimodal requests | `tests/unittest/_torch/models/test_minimax_m3_vl.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`, `tests/unittest/_torch/models/test_minimax_m3_vl_spec_reuse.py` |
| 2026-10-28 | [#20176](https://github.com/NVIDIA/TensorRT-LLM/pull/20176) | merged | [TRTLLM-16963][feat] Enable MiniMax-H3 DiT tensor parallelism | `examples/visual_gen/configs/minimax-h3-bf16-tp2.yaml`, `examples/visual_gen/configs/minimax-h3-bf16-2gpu.yaml`, `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` |
| 2026-10-28 | [#21080](https://github.com/NVIDIA/TensorRT-LLM/pull/21080) | merged | [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases | `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` |
| 2026-10-28 | [#20694](https://github.com/NVIDIA/TensorRT-LLM/pull/20694) | merged | [None][fix] Load compressed-tensors NVFP4 weights in MiniMax-M3 | `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py` |
| 2026-10-29 | [#20693](https://github.com/NVIDIA/TensorRT-LLM/pull/20693) | merged | [None][fix] Derive MiniMax-M3 index-K cache layers from the model config | `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` |
| 2026-10-29 | [#20695](https://github.com/NVIDIA/TensorRT-LLM/pull/20695) | merged | [None][fix] MiniMax-M3 VL: forward video metadata so videos get timestamps | `tests/unittest/_torch/models/test_minimax_m3_vl.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` |
| 2026-10-29 | [#20922](https://github.com/NVIDIA/TensorRT-LLM/pull/20922) | merged | [TRTLLM-17389][feat] Serve MiniMax-M3.1-Flash with its bundled DSpark drafter | `tests/unittest/_torch/speculative/hw_agnostic/test_minimax_dspark_draft.py`, `tensorrt_llm/_torch/models/modeling_dspark.py`, `tensorrt_llm/_torch/models/modeling_dflash.py` |
| 2026-10-31 | [#20306](https://github.com/NVIDIA/TensorRT-LLM/pull/20306) | merged | [None][feat] MiniMax-M3 NVFP4 low-latency decode megakernel for modeling_v2 for Blackwell | `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/test_modeling_v2_m3_dispatch.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/spec/test_modeling_v2_m3_draft_step.py` |
| 2026-11-03 | [#19757](https://github.com/NVIDIA/TensorRT-LLM/pull/19757) | merged | [#19755][fix] Stream MiniMax-M2 tool-call arguments as deltas | `tensorrt_llm/serve/tool_parser/minimax_m2_parser.py` |
| 2026-11-04 | [#20623](https://github.com/NVIDIA/TensorRT-LLM/pull/20623) | merged | [None][feat] MiniMax-M3 NVFP4 low latency decode megakernel for Rubin (sm_107) TP2 / TP4 / TP8 in modeling_v2 | `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/kernels/moe/m3_moe_kernel.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/m3_moe/m3_moe16_kernel.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/kernels/gemm/m3_mx_gemv_kernel.py` |
| 2026-11-07 | [#21671](https://github.com/NVIDIA/TensorRT-LLM/pull/21671) | merged | [https://nvbugs/7028062][fix] Fix MiniMax test subprocess imports | `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/comm/_rank_job.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/comm/_rank_job.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/comm/_rank_job.py` |
| 2026-11-10 | [#20848](https://github.com/NVIDIA/TensorRT-LLM/pull/20848) | merged | [TRTLLM-17393][perf] MiniMax-M3 sparse attention: trim per-step host work | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` |
| 2026-11-10 | [#21832](https://github.com/NVIDIA/TensorRT-LLM/pull/21832) | merged | [None][test] Remove GLM-5, Qwen3 and DSV4-Pro gen_only perf-sanity cases; add MiniMax-M3, Kimi-K3 and GLM-5.3-Flash cases | `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` |
| 2026-11-11 | [#20847](https://github.com/NVIDIA/TensorRT-LLM/pull/20847) | merged | [TRTLLM-17388][feat] MiniMax-M3: load the compressed-tensors NVFP4 MoE packaging | `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` |
| 2026-11-13 | [#21815](https://github.com/NVIDIA/TensorRT-LLM/pull/21815) | merged | [https://nvbugs/7028061][fix] Align MiniMax M3 Eagle3 draft-loop API | `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_modeling_v2_eagle3_worker_api.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/modeling.py` |
| 2026-11-17 | [#21946](https://github.com/NVIDIA/TensorRT-LLM/pull/21946) | merged | [https://nvbugs/7054054][fix] Correct MiniMax M3 attention and GEMM validation | `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/gemm/test_modeling_v2_m3_pinned_gemm.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/gemm/test_modeling_v2_m3_pinned_gemm.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/gemm/test_modeling_v2_m3_mxfp8_pinned_gemm.py` |
| 2026-11-18 | [#21363](https://github.com/NVIDIA/TensorRT-LLM/pull/21363) | merged | [TRTLLM-17385][feat] MiniMax-M3: host the DSpark drafter's KV in the target's KV cache manager, including disaggregated serving | `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_unified_draft_kv.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` |
| 2026-11-18 | [#22172](https://github.com/NVIDIA/TensorRT-LLM/pull/22172) | merged | [None][test] Add coverage for MiniMaxM3SparseForConditionalGeneration | `tests/unittest/_torch/models/test_minimax_m3.py` |
| 2026-11-18 | [#22486](https://github.com/NVIDIA/TensorRT-LLM/pull/22486) | merged | [None][chore] Use 50 steps for MiniMax-H3 defaults and quality tests | `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py`, `examples/visual_gen/models/minimax_h3.py` |
| 2026-11-20 | [#22261](https://github.com/NVIDIA/TensorRT-LLM/pull/22261) | merged | [None][feat] Mass merge back MiniMax-M3.1-Flash optimization for Rubin (SM107) to the Modeling V2 | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py` |
| 2026-11-24 | [#22744](https://github.com/NVIDIA/TensorRT-LLM/pull/22744) | merged | [None][test] Make the MiniMax-M3 malformed-buffer tests order-independent | `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/moe/test_modeling_v2_m3_moe_engine.py` |
| 2026-11-25 | [#22479](https://github.com/NVIDIA/TensorRT-LLM/pull/22479) | merged | [https://nvbugs/7090784][fix] Fix MiniMax M3 fullgraph context warmup | `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/modeling.py` |
| 2026-11-27 | [#21848](https://github.com/NVIDIA/TensorRT-LLM/pull/21848) | merged | [None][fix] Fix two synchronization gaps in the MiniMax M3 low-M split-K GEMM | `tests/unittest/_torch/modeling_v2/models/minimax_m3/kernels/gemm/test_modeling_v2_m3_lowm_splitk_sync.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/gemm/m3_lowm_splitk.py` |
| 2026-11-28 | [#22633](https://github.com/NVIDIA/TensorRT-LLM/pull/22633) | merged | [TRTLLM-18290][refactor] Add opt-in Modeling V2 pipelines for MiniMax-H3 and FastH3 | `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py` |
| 2026-11-28 | [#22410](https://github.com/NVIDIA/TensorRT-LLM/pull/22410) | merged | [TRTLLM-16290][feat] Support MiniMax-M3 sparse KV offload | `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/routing.py` |
| 2026-11-30 | [#22940](https://github.com/NVIDIA/TensorRT-LLM/pull/22940) | merged | [None][test] MiniMax-M3 MSA: prewarm the fmha_sm100 kernels concurrently | `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` |
| 2026-12-04 | [#23090](https://github.com/NVIDIA/TensorRT-LLM/pull/23090) | merged | [https://nvbugs/7158915][fix] Support MiniMax-M3 SM103 fullgraph prefill | `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_capture_boundary.py` |
| 2026-12-05 | [#23013](https://github.com/NVIDIA/TensorRT-LLM/pull/23013) | merged | [TRTLLM-18291][refactor] Retire MiniMax-H3 Modeling V1 and run DeCo-Attention on V2 | `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/dense_attention.py` |
| 2026-12-09 | [#23284](https://github.com/NVIDIA/TensorRT-LLM/pull/23284) | merged | [None][perf] MiniMax-H3 Modeling V2: fused SM100 kernels, cross-block/cross-step AdaLN, VAE overlap, and 50L text encoder | `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_cute.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py` |
| 2026-12-09 | [#21089](https://github.com/NVIDIA/TensorRT-LLM/pull/21089) | merged | [TRTLLM-18512][feat] MiniMax-H3 Modeling V2: load pre-quantized NVFP4 / FP8 checkpoints | `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/weights.py` |
| 2026-12-10 | [#23710](https://github.com/NVIDIA/TensorRT-LLM/pull/23710) | merged | [None][refactor] Clean up MiniMax-H3 V2 fusion boundaries, global failure latches, and hot-path SM checks | `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_vae.py` |
| 2026-12-11 | [#22263](https://github.com/NVIDIA/TensorRT-LLM/pull/22263) | merged | [None][feat] Mass merge back MiniMax-M3.1-Flash runtime optimizations for Rubin (SM107) | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/sm107/tp2/autotuner_cache.json`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py` |
| 2026-12-11 | [#23716](https://github.com/NVIDIA/TensorRT-LLM/pull/23716) | merged | [None][refactor] Split MiniMax-H3 Linear quantization GEMM paths into strategies and remove implicit V1 globals | `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear_strategies.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_linear_strategies.py` |
| 2026-12-12 | [#23274](https://github.com/NVIDIA/TensorRT-LLM/pull/23274) | merged | [https://nvbugs/7135737][fix] Select the MiniMax-M3.1 fc-shard cuBLASLt config per device | `tests/unittest/_torch/modeling_v2/models/minimax_m3/ops/gemm/test_m31_flash_fc_shard.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fcShardGemmOp.cpp`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/gemm/m31_fc_shard.py` |
| 2026-12-12 | [#23845](https://github.com/NVIDIA/TensorRT-LLM/pull/23845) | merged | [None][perf] MiniMax-H3: FA4 tail split, gate_up work slots, per-request row-timestep plan | `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_minimax_h3_scheduler_packing.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/packing.py` |
| 2026-12-15 | [#23848](https://github.com/NVIDIA/TensorRT-LLM/pull/23848) | merged | [None][perf] MiniMax-H3: peer-write Ulysses exchange and rank-local projections | `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_push_cute.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write_ce.py` |
| 2026-12-15 | [#23708](https://github.com/NVIDIA/TensorRT-LLM/pull/23708) | merged | [TRTLLM-18341][test] Add MiniMax M3.1 Flash two-node stress coverage | `tests/integration/defs/stress_test/disaggregated/configs/minimax_m31_flash_1p1d_dep4.yaml`, `tests/unittest/_torch/models/test_minimax_m3_vl.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` |
| 2026-12-16 | [#23964](https://github.com/NVIDIA/TensorRT-LLM/pull/23964) | merged | [None][perf] VisualGen FA4: choose the 2-CTA forward per call; MiniMax-H3 asks for it on SM 107 | `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_dense_attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/fa4.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_dependencies.py` |
| 2026-12-16 | [#23963](https://github.com/NVIDIA/TensorRT-LLM/pull/23963) | merged | [None][feat] MiniMax-H3: Ulysses peer write on SM103/SM107 and across hosts; Rubin H3 kernels | `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/gate_up_swiglu_sm107.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_qkv_qk_rope.py` |
| 2026-12-17 | [#24194](https://github.com/NVIDIA/TensorRT-LLM/pull/24194) | merged | [None][fix] Check MPI world size for MiniMax M3.1 Flash TP8 and DEP8 tests | `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/test_accuracy.py`, `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/test_accuracy.py` |
| 2026-12-18 | [#24029](https://github.com/NVIDIA/TensorRT-LLM/pull/24029) | merged | [None][feat] MiniMax-M3.1-Flash sm103 DEP4 context ModelCore | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/msa_ctx/k2q_persist.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/kernels/moe_tail.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/modeling.py` |
| 2026-12-18 | [#23797](https://github.com/NVIDIA/TensorRT-LLM/pull/23797) | merged | [None][feat] Add opt-in SeaCache for MiniMax-H3 text-to-video with audio | `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` |
| 2026-12-19 | [#24184](https://github.com/NVIDIA/TensorRT-LLM/pull/24184) | merged | [None][feat] MiniMax-M3.1 sm103: MSA v1 dependency and shared family kernels | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fusedSoftmaxToppSm103.cu`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/msa/test_msa_v1_build_utils.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/m31_fused_softmax_topp.py` |
| 2026-12-19 | [#24035](https://github.com/NVIDIA/TensorRT-LLM/pull/24035) | merged | [None][feat] MiniMax-M3.1-Flash sm103 DEP16/DEP32 generation ModelCore | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/layers/kernels/dense_blockscaled_gemm_weight_first.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/attention/qkv_producer_fold_gemm.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/layers/kernels/m31_d16p_norm.py` |
| 2026-12-19 | [#23934](https://github.com/NVIDIA/TensorRT-LLM/pull/23934) | merged | [TRTLLM-17266][refactor] Register tool and reasoning parsers with shared NameRegistry and add DeepSeek-V3.1 / MiniMax-M2 auto coverage | `tensorrt_llm/serve/tool_parser/minimax_m2_parser.py`, `tensorrt_llm/serve/tool_parser/minimax_m3_parser.py`, `tensorrt_llm/llmapi/reasoning/minimax_m3.py` |
| 2026-12-21 | [#24085](https://github.com/NVIDIA/TensorRT-LLM/pull/24085) | merged | [None][feat] MiniMax-M3.1-Flash sm103 TP4/TP8 decode ModelCores | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/ops/m3_moe/m3_moe_kernel.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/ops/m3_moe/m3_moe_kernel_b2lag.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/modeling.py` |
| 2026-12-21 | [#23706](https://github.com/NVIDIA/TensorRT-LLM/pull/23706) | merged | [https://nvbugs/7224546][fix] Preserve MiniMax-H3 offload parity | `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/pipeline.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/_pipeline_fixtures.py` |
| 2026-12-22 | [#23550](https://github.com/NVIDIA/TensorRT-LLM/pull/23550) | merged | [#22891][fix] Address MiniMax-H3 V2 attention, FP8 descale, sharder, and DeCo follow-ups | `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_dense_attention.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py` |
| 2026-12-22 | [#24441](https://github.com/NVIDIA/TensorRT-LLM/pull/24441) | merged | [None][perf] MiniMax-H3: add Blackwell SM100/SM103 CuTe-DSL 2-CTA DiT attention | `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/dit_attn_cute.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_dit_attn_cute.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/dit_attn_cute.py` |
| 2026-12-24 | [#24568](https://github.com/NVIDIA/TensorRT-LLM/pull/24568) | merged | [None][chore] MiniMax-M3.1 MSA: Remove decode functionality no longer needed | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/msa/msa_decode.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/test_dep_attention_planning.py` |

## Per-PR Diff Audit Cards

### PR #10532 - [None][feat] MiniMax M2 support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/10532
- Status/date: merged / 2026-01-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm2.py`; associated commits `e7882d5c7423`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +417/-3, 501 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm2.py` added +314/-0 (314 lines); hunks: -0,0 +1,314; symbols: MiniMaxM2MoE, __init__, load_weights, forward, touching `MiniMaxM2MoE, __init__, load_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm2.py` added +314/-0 (314 lines); hunks: -0,0 +1,314; symbols: MiniMaxM2MoE, __init__, load_weights, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm2.py
@@ -0,0 +1,314 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm2.py` added +314/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #12182 - [https://nvbugs/5879588][fix] fix MiniMax model loading bugs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12182
- Status/date: merged / 2026-03-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm2.py`; associated commits `822f401b9bd8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +24/-13, 70 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +24/-12 (36 lines); hunks: -40,6 +40,26; -60,30 +80,22 @@ def __init__(; symbols: _EScoreCorrectionBiasHolder, __init__, load_weights, MiniMaxM2MoE, touching `_EScoreCorrectionBiasHolder, __init__, load_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +24/-12 (36 lines); hunks: -40,6 +40,26; -60,30 +80,22 @@ def __init__(; symbols: _EScoreCorrectionBiasHolder, __init__, load_weights, MiniMaxM2MoE
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm2.py
@@ -40,6 +40,26 @@
+class _EScoreCorrectionBiasHolder(nn.Module):
+    """Holds e_score_correction_bias so the generic weight loader visits it with a narrow
+    prefix (block_sparse_moe.e_score_correction_bias). This avoids mark_consumed deleting
+    the whole block_sparse_moe prefix before gate and experts.backend load (see #11119).
+    """
+    def __init__(self, num_experts: int):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +24/-12
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/waives.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #12163 - [None][feat] Minimax RMS norm optimization

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12163
- Status/date: merged / 2026-04-20
- Trace source: `git log --name-only -- <model-files>` found it through `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.cu`, `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.h`, `tensorrt_llm/_torch/models/modeling_minimaxm2.py`, `tests/microbenchmarks/minimax_all_reduce.py`; associated commits `a56a8d2435b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +1721/-32, 1865 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +64/-26 (90 lines); hunks: -19,16 +19,18; -114,6 +116,38 @@ def forward(; symbols: forward, MiniMaxRMSNorm, __init__, load_weights, touching `forward, MiniMaxRMSNorm, __init__`; `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.cu` added +885/-0 (885 lines); hunks: -0,0 +1,885; symbols: IndexHelper, touching `IndexHelper`; `tests/microbenchmarks/minimax_all_reduce.py` added +297/-0 (297 lines); hunks: -0,0 +1,297; symbols: profile_minimax_allreduce_rms, func, profile_minimax_allreduce_rms_qk, minimax_allreduce_benchmark, touching `profile_minimax_allreduce_rms, func, profile_minimax_allreduce_rms_qk`; `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.h` added +83/-0 (83 lines); hunks: -0,0 +1,83.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +64/-26 (90 lines); hunks: -19,16 +19,18; -114,6 +116,38 @@ def forward(; symbols: forward, MiniMaxRMSNorm, __init__, load_weights
  - `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.cu` added +885/-0 (885 lines); hunks: -0,0 +1,885; symbols: IndexHelper
  - `tests/microbenchmarks/minimax_all_reduce.py` added +297/-0 (297 lines); hunks: -0,0 +1,297; symbols: profile_minimax_allreduce_rms, func, profile_minimax_allreduce_rms_qk, minimax_allreduce_benchmark
  - `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.h` added +83/-0 (83 lines); hunks: -0,0 +1,83
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm2.py
@@ -19,16 +19,18 @@
-from tensorrt_llm.functional import PositionEmbeddingType
+from tensorrt_llm.functional import AllReduceStrategy, PositionEmbeddingType
+from tensorrt_llm.mapping import Mapping
+from ..distributed import AllReduce, MiniMaxAllReduceRMS
-from ..modules.linear import Linear
+from ..modules.linear import Linear, TensorParallelMode, copy_weight, load_weight_shard
diff -- cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.cu
@@ -0,0 +1,885 @@
+/*
+ * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
+ * You may obtain a copy of the License at
diff -- tests/microbenchmarks/minimax_all_reduce.py
@@ -0,0 +1,297 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +64/-26; `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.cu` added +885/-0; `cpp/tensorrt_llm/kernels/communicationKernels/MiniMaxReduceRMSKernel.h` added +83/-0
  - tests: `tests/microbenchmarks/minimax_all_reduce.py` added +297/-0
- Risk and verification: The diff ships test coverage in `tests/microbenchmarks/minimax_all_reduce.py`, `tests/unittest/_torch/multi_gpu/test_allreduce.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14314 - [TRTLLM-12762][fix] Enable multi-node TP for MiniMax-M2

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14314
- Status/date: merged / 2026-05-28
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm2.py`; associated commits `82679b58ab6c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +46/-2, 103 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +46/-2 (48 lines); hunks: -19,6 +19,7; -119,7 +120,13 @@ def forward(; symbols: forward, MiniMaxRMSNorm, __init__, load_weights, touching `forward, MiniMaxRMSNorm, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +46/-2 (48 lines); hunks: -19,6 +19,7; -119,7 +120,13 @@ def forward(; symbols: forward, MiniMaxRMSNorm, __init__, load_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm2.py
@@ -19,6 +19,7 @@
+from tensorrt_llm._ipc_utils import can_access_peer
@@ -119,7 +120,13 @@ def forward(
-        self, *, hidden_size: int, eps: float, mapping: Mapping, dtype: torch.dtype = torch.bfloat16
+        self,
+        *,
+        hidden_size: int,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +46/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minimaxm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15292 - [None][feat] BREAKING: Add MiniMax-M3 PyTorch backend bring-up with API changes

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15292
- Status/date: merged / 2026-06-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`, `tensorrt_llm/serve/tool_parser/minimax_m3_parser.py`, `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/models/test_minimax_m3_vl.py`; associated commits `2a18bd4e4051`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +11125/-76, 11602 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3_vl.py` added +2178/-0 (2178 lines); hunks: -0,0 +1,2178; symbols: _checkpoint_path, _has_cuda, _make_vision_config_dict, test_clip_vision_config_from_dict_uses_checkpoint_fields, touching `_checkpoint_path, _has_cuda, _make_vision_config_dict`; `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` added +2081/-0 (2081 lines); hunks: -0,0 +1,2081; symbols: compute_visual_token_count, compute_visual_token_counts, expand_multimodal_placeholders, merge_multimodal_embeddings, touching `compute_visual_token_count, compute_visual_token_counts, expand_multimodal_placeholders`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` added +1641/-0 (1641 lines); hunks: -0,0 +1,1641; symbols: is_minimax_m3_vl_config, _wrap_dict_as_config, get_text_config, get_text_model_config, touching `is_minimax_m3_vl_config, _wrap_dict_as_config, get_text_config`; `tests/unittest/_torch/models/test_minimax_m3.py` added +973/-0 (973 lines); hunks: -0,0 +1,973; symbols: _make_text_config, _make_vl_config, _checkpoint_path, _has_cuda, touching `_make_text_config, _make_vl_config, _checkpoint_path`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3_vl.py` added +2178/-0 (2178 lines); hunks: -0,0 +1,2178; symbols: _checkpoint_path, _has_cuda, _make_vision_config_dict, test_clip_vision_config_from_dict_uses_checkpoint_fields
  - `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` added +2081/-0 (2081 lines); hunks: -0,0 +1,2081; symbols: compute_visual_token_count, compute_visual_token_counts, expand_multimodal_placeholders, merge_multimodal_embeddings
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` added +1641/-0 (1641 lines); hunks: -0,0 +1,1641; symbols: is_minimax_m3_vl_config, _wrap_dict_as_config, get_text_config, get_text_model_config
  - `tests/unittest/_torch/models/test_minimax_m3.py` added +973/-0 (973 lines); hunks: -0,0 +1,973; symbols: _make_text_config, _make_vl_config, _checkpoint_path, _has_cuda
  - `tensorrt_llm/serve/tool_parser/minimax_m3_parser.py` added +222/-0 (222 lines); hunks: -0,0 +1,222; symbols: _get_param_type, _coerce_value, MiniMaxM3ToolParser, __init__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3_vl.py
@@ -0,0 +1,2178 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""MiniMax-M3 VL model surface weight accounting.
+This test file covers / acceptance item #1: the real MiniMax-M3
+VL checkpoint loads with nonempty ``vision_tower.*``,
+``multi_modal_projector.*``, and ``patch_merge_mlp.*`` weights, and the
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py
@@ -0,0 +1,2081 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""MiniMax-M3 VL vision-side modules and multimodal runtime wiring.
+Contains the vision tower (patch embed -> pre-LN -> 32 encoder layers
+with 3D RoPE attention -> projector -> patch merger), the placeholder
+expansion helpers (``image_grid_thw`` / ``video_grid_thw`` ->
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -0,0 +1,1641 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3_vl.py` added +2178/-0; `tests/unittest/_torch/models/test_minimax_m3.py` added +973/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` added +2081/-0; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` added +1641/-0; `tensorrt_llm/serve/tool_parser/minimax_m3_parser.py` added +222/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15587 - [None][doc] Add deploy guide for Minimax M3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15587
- Status/date: merged / 2026-06-26
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `examples/configs/curated/minimax-m3-throughput.yaml`; associated commits `a6f29f500e41`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +370/-1, 409 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/configs/curated/minimax-m3-throughput.yaml` added +15/-0 (15 lines); hunks: -0,0 +1,15; `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` added +328/-0 (328 lines); hunks: -0,0 +1,328.
- Code diff details:
  - `examples/configs/curated/minimax-m3-throughput.yaml` added +15/-0 (15 lines); hunks: -0,0 +1,15
  - `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` added +328/-0 (328 lines); hunks: -0,0 +1,328
- Key code excerpts:

```diff
diff -- examples/configs/curated/minimax-m3-throughput.yaml
@@ -0,0 +1,15 @@
+max_batch_size: 256
+max_num_tokens: 8192
+tensor_parallel_size: 8
+moe_expert_parallel_size: 8
+enable_attention_dp: true
+trust_remote_code: true
diff -- docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md
@@ -0,0 +1,328 @@
+# Deployment Guide for MiniMax-M3 on TensorRT LLM
+## Introduction
+This deployment guide provides step-by-step instructions for running the MiniMax-M3 model using TensorRT LLM. It covers the complete setup required; from accessing model weights a
+MiniMax-M3 is a Mixture-of-Experts (MoE) model that uses MiniMax block-sparse attention. The first few layers use dense attention with a dense MLP, while the remaining layers comb
+MiniMax-M3 is served in **BF16**; no FP8/NVFP4 serving path is supported at this time. The block-sparse attention path does **not** currently support KV cache reuse or Multi-Token
+This guide deploys MiniMax-M3 on **8x NVIDIA GB200 GPUs across 2 nodes** (4 GPUs per node) using Slurm and the `trtllm-llmapi-launch` multi-node launcher, with the MoE experts dis
```

- Extracted files (not manually reviewed):
  - docs: `examples/configs/curated/minimax-m3-throughput.yaml` added +15/-0; `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` added +328/-0
- Risk and verification: This is mostly docs/examples in `docs/source/_static/config_db.json`, `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `docs/source/deployment-guide/index.rst`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #15687 - [TRTLLM-13458][feat] Support Minimax M3 MXFP8 checkpoint

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15687
- Status/date: merged / 2026-07-01
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `examples/configs/curated/minimax-m3-throughput.yaml`; associated commits `9de285042260`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +98/-31, 280 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/configs/curated/minimax-m3-throughput.yaml` modified +10/-1 (11 lines); hunks: -1,13 +1,22; `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +29/-12 (41 lines); hunks: -6,15 +6,20 @@ This deployment guide provides step-by-step instructions for r...; -24,24 +29,36 @@ The guide is intended for developers and practitioners seeki...; `tensorrt_llm/_torch/modules/fused_moe/routing.py` modified +10/-3 (13 lines); hunks: -677,9 +677,16 @@ def __init__(; symbols: __init__, apply, touching `__init__, apply`.
- Code diff details:
  - `examples/configs/curated/minimax-m3-throughput.yaml` modified +10/-1 (11 lines); hunks: -1,13 +1,22
  - `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +29/-12 (41 lines); hunks: -6,15 +6,20 @@ This deployment guide provides step-by-step instructions for r...; -24,24 +29,36 @@ The guide is intended for developers and practitioners seeki...
  - `tensorrt_llm/_torch/modules/fused_moe/routing.py` modified +10/-3 (13 lines); hunks: -677,9 +677,16 @@ def __init__(; symbols: __init__, apply
- Key code excerpts:

```diff
diff -- examples/configs/curated/minimax-m3-throughput.yaml
@@ -1,13 +1,22 @@
+# Cap max_seq_len explicitly. Without this cap the warmup decode used for
+# CUDA-graph capture inherits the checkpoint's max_position_embeddings
+# (1M for MXFP8, 512K for BF16), which makes both the dense GQA expansion
+# in `_dense_forward` and the per-Q FP32 slab in `_sparse_gqa_masked`
+# allocate gigabyte-scale temporaries that exceed the caching allocator's
+# graph-safe path and fail capture with cudaErrorStreamCaptureUnsupported.
diff -- docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md
@@ -6,15 +6,20 @@ This deployment guide provides step-by-step instructions for running the MiniMax
-MiniMax-M3 is served in **BF16**; no FP8/NVFP4 serving path is supported at this time. The block-sparse attention path does **not** currently support KV cache reuse or Multi-Token
+TensorRT LLM supports two precisions for MiniMax-M3:
+* **BF16** — the official upstream checkpoint from MiniMaxAI.
+* **MXFP8** — an NVIDIA-published checkpoint that quantizes the MoE/Linear weights to MXFP8 while keeping activations and the KV cache in BF16. The weights occupy ~half the memory
+The block-sparse attention path does **not** currently support KV cache reuse or Multi-Token Prediction (MTP) in this release.
-* GPU: 8x NVIDIA GB200 GPUs across 2 nodes (4 GPUs per node). Tensor/expert parallelism of 8 (`--tp_size 8 --moe_expert_parallel_size 8`) spans all 8 GPUs, and the model is served
diff -- tensorrt_llm/_torch/modules/fused_moe/routing.py
@@ -677,9 +677,16 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - docs: `examples/configs/curated/minimax-m3-throughput.yaml` modified +10/-1; `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +29/-12
  - runtime: `tensorrt_llm/_torch/modules/fused_moe/routing.py` modified +10/-3
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15857 - [TRTLLM-13458][feat] Support Minimax M3 NVFP4 checkpoint

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15857
- Status/date: merged / 2026-07-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`; associated commits `a0e65c6e00b0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +157/-7, 277 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +21/-0 (21 lines); hunks: -31,6 +31,7; -352,6 +353,24 @@ class MiniMaxM3MoE(nn.Module):; symbols: MiniMaxM3MoE, _get_experts_quant_config, __init__, touching `MiniMaxM3MoE, _get_experts_quant_config, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +21/-0 (21 lines); hunks: -31,6 +31,7; -352,6 +353,24 @@ class MiniMaxM3MoE(nn.Module):; symbols: MiniMaxM3MoE, _get_experts_quant_config, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -31,6 +31,7 @@
+from tensorrt_llm.models.modeling_utils import QuantConfig
@@ -352,6 +353,24 @@ class MiniMaxM3MoE(nn.Module):
+    @staticmethod
+    def _get_experts_quant_config(model_config: "ModelConfig", layer_idx: int) -> QuantConfig:
+        """Return the per-layer quant config for the routed experts.
+        For MIXED_PRECISION checkpoints (MXFP8 base + NVFP4 experts),
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +21/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15937 - [TRTLLM-13973][fix] Restrict MiniMax M3 dense SDPA backends

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15937
- Status/date: merged / 2026-07-06
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`; associated commits `1ae65a64abf4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +24/-16, 68 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +24/-16 (40 lines); hunks: -27,6 +27,7; -46,6 +47,11; symbols: _dense_forward, touching `_dense_forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +24/-16 (40 lines); hunks: -27,6 +27,7; -46,6 +47,11; symbols: _dense_forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -27,6 +27,7 @@
+from torch.nn.attention import SDPBackend, sdpa_kernel
@@ -46,6 +47,11 @@
+# Dense layers use SDPA with non-contiguous Q/K/V and a bool attn_mask.
+# Limit backends to memory-efficient and math; cuDNN SDPA fails for this layout,
+# and flash SDPA does not accept attn_mask.
+_DENSE_SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +24/-16
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minimaxm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15923 - [TRTLLM-13968][fix] Enable MiniMax M3 piecewise CUDA graphs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15923
- Status/date: merged / 2026-07-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`; associated commits `211482b36ac9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +315/-94, 759 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +146/-45 (191 lines); hunks: -45,7 +45,13; -579,6 +585,49 @@ def forward(self, hidden_states: torch.Tensor):; symbols: forward, _extract_minimax_m3_attention_extra_attrs, minimax_m3_attn_custom_op_inplace, MiniMaxM3Attention, touching `forward, _extract_minimax_m3_attention_extra_attrs, minimax_m3_attn_custom_op_inplace`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +146/-45 (191 lines); hunks: -45,7 +45,13; -579,6 +585,49 @@ def forward(self, hidden_states: torch.Tensor):; symbols: forward, _extract_minimax_m3_attention_extra_attrs, minimax_m3_attn_custom_op_inplace, MiniMaxM3Attention
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -45,7 +45,13 @@
-from ..utils import ActivationType, AuxStreamType, EventType
+from ..utils import (
+    ActivationType,
+    AuxStreamType,
+    EventType,
+    get_model_extra_attrs,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +146/-45
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16291 - [TRTLLM-14019][feat] Add MiniMax-M3 MSA sparse attention backend [revised]

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16291
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`; associated commits `45d1c111ece2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 41 files, +2836/-961, 4519 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +36/-18 (54 lines); hunks: -35,7 +35,17; -911,11 +921,6 @@ def _dense_attention_core(; symbols: _dense_attention_core, _attention_core, _sparse_forward, touching `_dense_attention_core, _attention_core, _sparse_forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +36/-18 (54 lines); hunks: -35,7 +35,17; -911,11 +921,6 @@ def _dense_attention_core(; symbols: _dense_attention_core, _attention_core, _sparse_forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -35,7 +35,17 @@
-from ..attention_backend.interface import PositionalEmbeddingParams, RopeParams
+from ..attention_backend.interface import (
+    AttentionForwardArgs,
+    PositionalEmbeddingParams,
+    RopeParams,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +36/-18
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16468 - [TRTLLM-14255][fix] migrate MiniMax M3 to loader v2 for TP8 support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16468
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/minimaxm3_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py`, `tests/unittest/_torch/models/test_minimax_m3.py`; associated commits `9e96f8b9e72b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +304/-33, 414 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: _make_mapper, _duplicate_heads, test_mapper_registration_and_mx_fallback, test_load_weights_exposes_weight_mapper, touching `_make_mapper, _duplicate_heads, test_mapper_registration_and_mx_fallback`; `tensorrt_llm/_torch/models/checkpoints/hf/minimaxm3_weight_mapper.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: MiniMaxM3HfWeightMapper, __init__, _duplicate_kv_weights, touching `MiniMaxM3HfWeightMapper, __init__, _duplicate_kv_weights`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +32/-23 (55 lines); hunks: -52,6 +52,8; -1453,20 +1455,6 @@ def forward(; symbols: forward, MiniMaxM3ForCausalLM, __init__, load_weights, touching `forward, MiniMaxM3ForCausalLM, __init__`; `tests/unittest/_torch/models/test_minimax_m3.py` modified +17/-10 (27 lines); hunks: -32,6 +32,9; -43,7 +46,7; symbols: test_minimax_m3_routing_method_default_scale_is_identity, test_text_norm_weights_real_loader_smoke, __init__, touching `test_minimax_m3_routing_method_default_scale_is_identity, test_text_norm_weights_real_loader_smoke, __init__`.
- Code diff details:
  - `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` added +198/-0 (198 lines); hunks: -0,0 +1,198; symbols: _make_mapper, _duplicate_heads, test_mapper_registration_and_mx_fallback, test_load_weights_exposes_weight_mapper
  - `tensorrt_llm/_torch/models/checkpoints/hf/minimaxm3_weight_mapper.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: MiniMaxM3HfWeightMapper, __init__, _duplicate_kv_weights
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +32/-23 (55 lines); hunks: -52,6 +52,8; -1453,20 +1455,6 @@ def forward(; symbols: forward, MiniMaxM3ForCausalLM, __init__, load_weights
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +17/-10 (27 lines); hunks: -32,6 +32,9; -43,7 +46,7; symbols: test_minimax_m3_routing_method_default_scale_is_identity, test_text_norm_weights_real_loader_smoke, __init__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py
@@ -0,0 +1,198 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/checkpoints/hf/minimaxm3_weight_mapper.py
@@ -0,0 +1,57 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -52,6 +52,8 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` added +198/-0; `tests/unittest/_torch/models/test_minimax_m3.py` modified +17/-10
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/minimaxm3_weight_mapper.py` added +57/-0; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +32/-23
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py`, `tests/unittest/_torch/models/test_minimax_m3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16696 - [None][feat] Add BaseMultimodalDummyInputsBuilder to minimaxm3_vl

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16696
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`; associated commits `b294868a77bf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +7/-2, 17 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +7/-2 (9 lines); hunks: -2071,9 +2071,14 @@ def get_minimax_m3_vl_input_processor_cls():; symbols: get_minimax_m3_vl_input_processor_cls, _Registered, touching `get_minimax_m3_vl_input_processor_cls, _Registered`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +7/-2 (9 lines); hunks: -2071,9 +2071,14 @@ def get_minimax_m3_vl_input_processor_cls():; symbols: get_minimax_m3_vl_input_processor_cls, _Registered
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py
@@ -2071,9 +2071,14 @@ def get_minimax_m3_vl_input_processor_cls():
-    from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor
+    from tensorrt_llm.inputs.registry import (
+        BaseMultimodalDummyInputsBuilder,
+        BaseMultimodalInputProcessor,
+    )
-    class _Registered(MiniMaxM3VLInputProcessor, BaseMultimodalInputProcessor):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +7/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #16017 - [TRTLLM-13969][feat] Support MiniMax M3 for Disaggregated Serving

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16017
- Status/date: merged / 2026-07-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py`; associated commits `8041493cf6c6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +4549/-1519, 7432 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` added +647/-0 (647 lines); hunks: -0,0 +1,647; symbols: _FakeKVCache, get_base_page_indices, _ShortFakeKVCache, test_minimax_cache_indices_support_block_count_limit, touching `_FakeKVCache, get_base_page_indices, _ShortFakeKVCache`; `tensorrt_llm/_torch/disaggregation/native/mixers/attention/peer.py` modified +421/-216 (637 lines); hunks: -1,3 +1,20; -12,107 +29,124; symbols: IdentityMapper, IntactMapper, regions, map, touching `IdentityMapper, IntactMapper, regions`; `tensorrt_llm/_torch/disaggregation/native/peer.py` modified +200/-89 (289 lines); hunks: -1,19 +1,38; -57,6 +76,33 @@ def register(self, peer_name: str, peer_rank: int, peer_ri: R...; symbols: register, peer_extractor, get_pool_mapping, exists, touching `register, peer_extractor, get_pool_mapping`; `cpp/tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.cpp` modified +20/-194 (214 lines); hunks: -347,164 +347,6 @@ NixlTransferStatus::~NixlTransferStatus() noexcept; -693,12 +535,8 @@ void NixlTransferAgent::registerMemory(RegisterDescs const&....
- Code diff details:
  - `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` added +647/-0 (647 lines); hunks: -0,0 +1,647; symbols: _FakeKVCache, get_base_page_indices, _ShortFakeKVCache, test_minimax_cache_indices_support_block_count_limit
  - `tensorrt_llm/_torch/disaggregation/native/mixers/attention/peer.py` modified +421/-216 (637 lines); hunks: -1,3 +1,20; -12,107 +29,124; symbols: IdentityMapper, IntactMapper, regions, map
  - `tensorrt_llm/_torch/disaggregation/native/peer.py` modified +200/-89 (289 lines); hunks: -1,19 +1,38; -57,6 +76,33 @@ def register(self, peer_name: str, peer_rank: int, peer_ri: R...; symbols: register, peer_extractor, get_pool_mapping, exists
  - `cpp/tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.cpp` modified +20/-194 (214 lines); hunks: -347,164 +347,6 @@ NixlTransferStatus::~NixlTransferStatus() noexcept; -693,12 +535,8 @@ void NixlTransferAgent::registerMemory(RegisterDescs const&...
  - `tensorrt_llm/_torch/attention_backend/sparse/minimax_m3/cache_manager.py` modified +85/-109 (194 lines); hunks: -1,5 +1,17; -17,17 +29,13; symbols: __init__, _extra_buffers_per_layer, get_disagg_role_mapper_kinds, _compute_num_total_slots
- Key code excerpts:

```diff
diff -- tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py
@@ -0,0 +1,647 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/disaggregation/native/mixers/attention/peer.py
@@ -1,3 +1,20 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/disaggregation/native/peer.py
@@ -1,19 +1,38 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` added +647/-0
  - runtime: `tensorrt_llm/_torch/disaggregation/native/mixers/attention/peer.py` modified +421/-216; `tensorrt_llm/_torch/disaggregation/native/peer.py` modified +200/-89; `cpp/tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.cpp` modified +20/-194; `tensorrt_llm/_torch/attention_backend/sparse/minimax_m3/cache_manager.py` modified +85/-109; `tensorrt_llm/_torch/disaggregation/resource/kv_extractor.py` modified +157/-30; `tensorrt_llm/_torch/disaggregation/native/transfer.py` modified +101/-76
- Risk and verification: The diff ships test coverage in `cpp/tests/unit_tests/executor/CMakeLists.txt`, `cpp/tests/unit_tests/executor/coalesceTest.cpp`, `cpp/tests/unit_tests/executor/transferAgentTest.cpp`, `tests/integration/test_lists/test-db/l0_a10.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16859 - [None][perf] Fuse MiniMax-M3 MoE routing

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16859
- Status/date: merged / 2026-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/models/test_minimax_m3.py`; associated commits `960530bc277b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +136/-21, 267 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +79/-0 (79 lines); hunks: -764,6 +764,85 @@ def test_minimax_m3_routing_method_default_scale_is_identit...; symbols: test_minimax_m3_routing_method_default_scale_is_identity, test_minimax_m3_fused_routing_matches_reference, test_minimax_m3_fused_routing_cuda_graph_replay_tracks_inputs, test_text_norm_weights_real_loader_smoke, touching `test_minimax_m3_routing_method_default_scale_is_identity, test_minimax_m3_fused_routing_matches_reference, test_minimax_m3_fused_routing_cuda_graph_replay_tracks_inputs`; `tensorrt_llm/_torch/models/modeling_step3p7.py` modified +3/-3 (6 lines); hunks: -377,8 +377,8 @@ class Step3p7MoeRoutingMethod(MiniMaxM2MoeRoutingMethod):; -903,7 +903,7 @@ def forward(; symbols: Step3p7MoeRoutingMethod, forward, touching `Step3p7MoeRoutingMethod, forward`; `tensorrt_llm/_torch/modules/fused_moe/routing.py` modified +21/-0 (21 lines); hunks: -676,12 +676,33 @@ def __init__(; symbols: __init__, apply, touching `__init__, apply`; `tensorrt_llm/_torch/modules/fused_moe/fused_moe_trtllm_gen.py` modified +9/-1 (10 lines); hunks: -47,7 +47,7; -649,6 +649,14 @@ def _extract_routing_params(self) -> RoutingParams:; symbols: _extract_routing_params, touching `_extract_routing_params`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +79/-0 (79 lines); hunks: -764,6 +764,85 @@ def test_minimax_m3_routing_method_default_scale_is_identit...; symbols: test_minimax_m3_routing_method_default_scale_is_identity, test_minimax_m3_fused_routing_matches_reference, test_minimax_m3_fused_routing_cuda_graph_replay_tracks_inputs, test_text_norm_weights_real_loader_smoke
  - `tensorrt_llm/_torch/models/modeling_step3p7.py` modified +3/-3 (6 lines); hunks: -377,8 +377,8 @@ class Step3p7MoeRoutingMethod(MiniMaxM2MoeRoutingMethod):; -903,7 +903,7 @@ def forward(; symbols: Step3p7MoeRoutingMethod, forward
  - `tensorrt_llm/_torch/modules/fused_moe/routing.py` modified +21/-0 (21 lines); hunks: -676,12 +676,33 @@ def __init__(; symbols: __init__, apply
  - `tensorrt_llm/_torch/modules/fused_moe/fused_moe_trtllm_gen.py` modified +9/-1 (10 lines); hunks: -47,7 +47,7; -649,6 +649,14 @@ def _extract_routing_params(self) -> RoutingParams:; symbols: _extract_routing_params
  - `cpp/tensorrt_llm/kernels/trtllmGenKernels/blockScaleMoe/runner.cu` modified +4/-4 (8 lines); hunks: -174,9 +174,9 @@ void Runner::run(void* routingLogits, void* routingBias, int...; -189,7 +189,7 @@ void Runner::run(void* routingLogits, void* routingBias, int...
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -764,6 +764,85 @@ def test_minimax_m3_routing_method_default_scale_is_identity():
+@pytest.mark.gpu
+@pytest.mark.skipif(not _has_cuda(), reason="fused MiniMax-M3 routing requires CUDA")
+@pytest.mark.parametrize("num_tokens", [1, 64, 8192])
+def test_minimax_m3_fused_routing_matches_reference(
+    num_tokens: int, monkeypatch: pytest.MonkeyPatch
+) -> None:
diff -- tensorrt_llm/_torch/models/modeling_step3p7.py
@@ -377,8 +377,8 @@ class Step3p7MoeRoutingMethod(MiniMaxM2MoeRoutingMethod):
-    feeds the bias pointer to the kernel. The MiniMax2 C++ routing path
-    hard-codes ``routeScale = 1.0f`` (see ``runner.cu``), so
+    feeds the bias pointer to the kernel. The generic MiniMax2 metadata does
+    not supply a route scale and therefore defaults to ``1.0f``, so
@@ -903,7 +903,7 @@ def forward(
-        # TRTLLMGen MiniMax2 kernel hard-codes routeScale=1.0, so apply
diff -- tensorrt_llm/_torch/modules/fused_moe/routing.py
@@ -676,12 +676,33 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +79/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_step3p7.py` modified +3/-3; `tensorrt_llm/_torch/modules/fused_moe/routing.py` modified +21/-0; `tensorrt_llm/_torch/modules/fused_moe/fused_moe_trtllm_gen.py` modified +9/-1; `cpp/tensorrt_llm/kernels/trtllmGenKernels/blockScaleMoe/runner.cu` modified +4/-4
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/modules/moe/test_moe_module.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16904 - [None][perf] Fuse index-q/index-k projections in MinimaxM3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16904
- Status/date: merged / 2026-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py`; associated commits `4b9012b965bb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +96/-105, 301 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +34/-74 (108 lines); hunks: -279,17 +279,11 @@ def test_get_moe_layer_ids_length_mismatch_raises():; -404,6 +398,7 @@ def test_minimax_m3_attention_dense_construction_matches_con...; symbols: test_get_moe_layer_ids_length_mismatch_raises, _make_attention_test_config, test_minimax_m3_attention_dense_construction_matches_config, test_minimax_m3_attention_apply_qk_norm_matches_reference, touching `test_get_moe_layer_ids_length_mismatch_raises, _make_attention_test_config, test_minimax_m3_attention_dense_construction_matches_config`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +62/-31 (93 lines); hunks: -52,7 +52,14; -64,7 +71,13; symbols: MiniMaxM3Attention, __init__, _sparse_forward, forward, touching `MiniMaxM3Attention, __init__, _sparse_forward`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +34/-74 (108 lines); hunks: -279,17 +279,11 @@ def test_get_moe_layer_ids_length_mismatch_raises():; -404,6 +398,7 @@ def test_minimax_m3_attention_dense_construction_matches_con...; symbols: test_get_moe_layer_ids_length_mismatch_raises, _make_attention_test_config, test_minimax_m3_attention_dense_construction_matches_config, test_minimax_m3_attention_apply_qk_norm_matches_reference
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +62/-31 (93 lines); hunks: -52,7 +52,14; -64,7 +71,13; symbols: MiniMaxM3Attention, __init__, _sparse_forward, forward
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -279,17 +279,11 @@ def test_get_moe_layer_ids_length_mismatch_raises():
-#  * Sparse index branch: ``index_q_proj`` is column-parallel and
-#    projects to ``num_index_heads * sparse_index_dim``;
-#    ``index_k_proj`` is **replicated** (tp_mode is None) and projects
-#    to **only** ``sparse_index_dim`` (single K per token, broadcast
-#    across all index heads for block-selection scoring) — this is the
-#    SGLang reference contract, confirmed by the M3 checkpoint shape
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -52,7 +52,14 @@
-from ..modules.linear import Linear, TensorParallelMode, copy_weight, load_weight_shard
+from ..modules.linear import (
+    Linear,
+    TensorParallelMode,
+    WeightMode,
+    WeightsLoadingConfig,
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +34/-74
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +62/-31
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/models/test_minimax_m3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17360 - [None][feat] Default MiniMax M2 to KV cache manager V2

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17360
- Status/date: merged / 2026-08-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm2.py`; associated commits `9deec3760619`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-1, 29 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +9/-1 (10 lines); hunks: -13,12 +13,15; -399,6 +402,11 @@ def forward(; symbols: forward, MiniMaxM2ForCausalLM, get_model_defaults, __init__, touching `forward, MiniMaxM2ForCausalLM, get_model_defaults`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +9/-1 (10 lines); hunks: -13,12 +13,15; -399,6 +402,11 @@ def forward(; symbols: forward, MiniMaxM2ForCausalLM, get_model_defaults, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm2.py
@@ -13,12 +13,15 @@
-from typing import Dict, List, Optional
+from typing import TYPE_CHECKING, Dict, List, Optional
+if TYPE_CHECKING:
+    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
@@ -399,6 +402,11 @@ def forward(
+    @classmethod
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm2.py` modified +9/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minimaxm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17565 - [https://nvbugs/6373561][fix] Fix minimax M3 E2E test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17565
- Status/date: merged / 2026-08-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py`; associated commits `24be2c11b88c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +100/-9, 177 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +38/-0 (38 lines); hunks: -37,9 +37,11; -53,6 +55,7; symbols: test_validate_sparse_attention_runtime_config_rejects_wrong_backend, test_validate_sparse_attention_runtime_config_accepts_minimax_m3, test_model_init_validates_sparse_attention_runtime_config, _make_text_config, touching `test_validate_sparse_attention_runtime_config_rejects_wrong_backend, test_validate_sparse_attention_runtime_config_accepts_minimax_m3, test_model_init_validates_sparse_attention_runtime_config`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +20/-0 (20 lines); hunks: -161,6 +161,25 @@ def get_text_model_config(; -1860,6 +1879,7 @@ class MiniMaxM3Model(DecoderModel):; symbols: get_text_model_config, _validate_sparse_attention_runtime_config, get_sparse_layer_ids, MiniMaxM3Model, touching `get_text_model_config, _validate_sparse_attention_runtime_config, get_sparse_layer_ids`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +38/-0 (38 lines); hunks: -37,9 +37,11; -53,6 +55,7; symbols: test_validate_sparse_attention_runtime_config_rejects_wrong_backend, test_validate_sparse_attention_runtime_config_accepts_minimax_m3, test_model_init_validates_sparse_attention_runtime_config, _make_text_config
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +20/-0 (20 lines); hunks: -161,6 +161,25 @@ def get_text_model_config(; -1860,6 +1879,7 @@ class MiniMaxM3Model(DecoderModel):; symbols: get_text_model_config, _validate_sparse_attention_runtime_config, get_sparse_layer_ids, MiniMaxM3Model
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -37,9 +37,11 @@
+    MiniMaxM3Model,
+    _validate_sparse_attention_runtime_config,
@@ -53,6 +55,7 @@
+from tensorrt_llm.llmapi import MiniMaxM3SparseAttentionConfig, RocketSparseAttentionConfig
@@ -65,6 +68,41 @@
+@pytest.mark.parametrize(
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -161,6 +161,25 @@ def get_text_model_config(
+def _validate_sparse_attention_runtime_config(
+    model_config: "ModelConfig[PretrainedConfig]",
+) -> None:
+    """Require the runtime backend that owns M3's metadata and index cache.
+    Both dense and sparse M3 layers use that cache manager, independent of
+    checkpoint precision or GPU architecture. Backend-specific constraints,
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +38/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +20/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/test_e2e.py`, `tests/integration/test_lists/waives.txt`, `tests/unittest/_torch/models/test_minimax_m3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17236 - [None][perf] Optimize MiniMax-M3 MSA block selection

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17236
- Status/date: merged / 2026-08-23
- Trace source: `git log --name-only -- <model-files>` found it through `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu`, `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.h`, `cpp/tensorrt_llm/thop/minimaxM3SelectBlocksOp.cpp`; associated commits `ca728f8562e2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +1263/-30, 1367 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu` added +567/-0 (567 lines); hunks: -0,0 +1,567; `cpp/tensorrt_llm/thop/minimaxM3SelectBlocksOp.cpp` added +103/-0 (103 lines); hunks: -0,0 +1,103; `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.h` added +36/-0 (36 lines); hunks: -0,0 +1,36.
- Code diff details:
  - `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu` added +567/-0 (567 lines); hunks: -0,0 +1,567
  - `cpp/tensorrt_llm/thop/minimaxM3SelectBlocksOp.cpp` added +103/-0 (103 lines); hunks: -0,0 +1,103
  - `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.h` added +36/-0 (36 lines); hunks: -0,0 +1,36
- Key code excerpts:

```diff
diff -- cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu
@@ -0,0 +1,567 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- cpp/tensorrt_llm/thop/minimaxM3SelectBlocksOp.cpp
@@ -0,0 +1,103 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.h
@@ -0,0 +1,36 @@
```

- Extracted files (not manually reviewed):
  - runtime: `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu` added +567/-0; `cpp/tensorrt_llm/thop/minimaxM3SelectBlocksOp.cpp` added +103/-0; `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.h` added +36/-0
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/attention/sparse/test_minimax_m3_msa_backend.py`, `tests/unittest/_torch/attention/sparse/test_minimax_m3_msa_selector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17318 - [None][perf] Use FP8 MiniMax-M3 MSA indexer QK

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17318
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `cpp/tensorrt_llm/kernels/minimaxM3Fp8IndexerKernel.cu`, `cpp/tensorrt_llm/kernels/minimaxM3Fp8IndexerKernel.h`, `cpp/tensorrt_llm/thop/minimaxM3Fp8IndexerOp.cpp`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py` and 6 files; associated commits `5ee95a10372b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1202/-38, 1575 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +65/-1 (66 lines); hunks: -982,6 +982,66 @@ def _fused_qk_norm_rope(; -1403,7 +1463,7 @@ def _msa_attention_core(; symbols: _fused_qk_norm_rope, _fused_fp8_index_qk_norm_rope, _expect_fused_qk_norm_rope, _msa_attention_core, touching `_fused_qk_norm_rope, _fused_fp8_index_qk_norm_rope, _expect_fused_qk_norm_rope`; `tests/unittest/_torch/models/test_minimax_m3.py` modified +26/-0 (26 lines); hunks: -31,6 +31,7; -795,6 +796,31 @@ def test_minimax_m3_fused_qk_norm_rope_index_matches_separa...; symbols: test_minimax_m3_fused_qk_norm_rope_index_matches_separate, test_minimax_m3_fp8_indexer_rejects_different_qk_norm_epsilons, test_minimax_m3_fused_qk_norm_rope_fallbacks, touching `test_minimax_m3_fused_qk_norm_rope_index_matches_separate, test_minimax_m3_fp8_indexer_rejects_different_qk_norm_epsilons, test_minimax_m3_fused_qk_norm_rope_fallbacks`; `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_indexer.py` added +349/-0 (349 lines); hunks: -0,0 +1,349; symbols: _assert_fp8_close, _reference, _strided_cache, _run, touching `_assert_fp8_close, _reference, _strided_cache`; `cpp/tensorrt_llm/kernels/minimaxM3Fp8IndexerKernel.cu` added +190/-0 (190 lines); hunks: -0,0 +1,190.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +65/-1 (66 lines); hunks: -982,6 +982,66 @@ def _fused_qk_norm_rope(; -1403,7 +1463,7 @@ def _msa_attention_core(; symbols: _fused_qk_norm_rope, _fused_fp8_index_qk_norm_rope, _expect_fused_qk_norm_rope, _msa_attention_core
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +26/-0 (26 lines); hunks: -31,6 +31,7; -795,6 +796,31 @@ def test_minimax_m3_fused_qk_norm_rope_index_matches_separa...; symbols: test_minimax_m3_fused_qk_norm_rope_index_matches_separate, test_minimax_m3_fp8_indexer_rejects_different_qk_norm_epsilons, test_minimax_m3_fused_qk_norm_rope_fallbacks
  - `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_indexer.py` added +349/-0 (349 lines); hunks: -0,0 +1,349; symbols: _assert_fp8_close, _reference, _strided_cache, _run
  - `cpp/tensorrt_llm/kernels/minimaxM3Fp8IndexerKernel.cu` added +190/-0 (190 lines); hunks: -0,0 +1,190
  - `cpp/tensorrt_llm/thop/minimaxM3Fp8IndexerOp.cpp` added +137/-0 (137 lines); hunks: -0,0 +1,137
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -982,6 +982,66 @@ def _fused_qk_norm_rope(
+    def _fused_fp8_index_qk_norm_rope(
+        self,
+        idx_qk: torch.Tensor,
+        position_ids: Optional[torch.Tensor],
+        attn_metadata: AttentionMetadata,
+    ) -> Optional[torch.Tensor]:
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -31,6 +31,7 @@
+from tensorrt_llm._torch.attention_backend.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention
@@ -795,6 +796,31 @@ def test_minimax_m3_fused_qk_norm_rope_index_matches_separate():
+@pytest.mark.cpu_only
+def test_minimax_m3_fp8_indexer_rejects_different_qk_norm_epsilons() -> None:
+    """The fused kernel has one epsilon, so Q/K norms must agree."""
+    attn = MiniMaxM3Attention.__new__(MiniMaxM3Attention)
diff -- tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_indexer.py
@@ -0,0 +1,349 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +65/-1; `cpp/tensorrt_llm/kernels/minimaxM3Fp8IndexerKernel.cu` added +190/-0; `cpp/tensorrt_llm/thop/minimaxM3Fp8IndexerOp.cpp` added +137/-0; `cpp/tensorrt_llm/kernels/minimaxM3Fp8IndexerKernel.h` added +55/-0
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +26/-0; `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_indexer.py` added +349/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/test-db/l0_cpu.yml`, `tests/unittest/_torch/attention/sparse/test_minimax_m3_msa_backend.py`, `tests/unittest/_torch/models/test_minimax_m3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17842 - [None][feat] Add the ported MiniMax-M3 decode kernels ahead of their wiring

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17842
- Status/date: merged / 2026-08-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/minimax_m3_index_decode_score.py`, `tests/microbenchmarks/minimax_m3_index_decode_score.py`; associated commits `0a373efd9f2b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +2781/-0, 2810 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/minimax_m3_index_decode_score.py` added +429/-0 (429 lines); hunks: -0,0 +1,429; symbols: _fp8_to_f16_mma_fragments, IndexDecodeScoreKernel, __init__, _swizzle_elems, touching `_fp8_to_f16_mma_fragments, IndexDecodeScoreKernel, __init__`; `tests/unittest/_torch/attention/sparse/test_minimax_m3_index_decode_score.py` added +408/-0 (408 lines); hunks: -0,0 +1,408; symbols: _flat_page_table, _runner, _reference_decode_index_score, _make_inputs, touching `_flat_page_table, _runner, _reference_decode_index_score`; `tests/microbenchmarks/minimax_m3_index_decode_score.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: _flat_page_table, _time_us, main, run_cutedsl, touching `_flat_page_table, _time_us, main`.
- Code diff details:
  - `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/minimax_m3_index_decode_score.py` added +429/-0 (429 lines); hunks: -0,0 +1,429; symbols: _fp8_to_f16_mma_fragments, IndexDecodeScoreKernel, __init__, _swizzle_elems
  - `tests/unittest/_torch/attention/sparse/test_minimax_m3_index_decode_score.py` added +408/-0 (408 lines); hunks: -0,0 +1,408; symbols: _flat_page_table, _runner, _reference_decode_index_score, _make_inputs
  - `tests/microbenchmarks/minimax_m3_index_decode_score.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: _flat_page_table, _time_us, main, run_cutedsl
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/cute_dsl_kernels/blackwell/minimax_m3_index_decode_score.py
@@ -0,0 +1,429 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-License-Identifier: Apache-2.0
+# Vendored from vLLM (Apache-2.0):
+# https://github.com/vllm-project/vllm/blob/6f91edf96d3f3272945809c04702380053bff4de/vllm/models/minimax_m3/nvidia/ops/index_decode_score.py
+"""CuTe DSL MiniMax-M3 index decode block-scoring kernel (Blackwell SM100).
diff -- tests/unittest/_torch/attention/sparse/test_minimax_m3_index_decode_score.py
@@ -0,0 +1,408 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-License-Identifier: Apache-2.0
+# PyTorch oracle vendored from vLLM (Apache-2.0), _reference_decode_index_score:
+# https://github.com/vllm-project/vllm/blob/6f91edf96d3f3272945809c04702380053bff4de/tests/kernels/attention/test_minimax_m3.py#L188
+"""Correctness tests for the CuTe DSL MiniMax-M3 indexer decode scorer.
diff -- tests/microbenchmarks/minimax_m3_index_decode_score.py
@@ -0,0 +1,114 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/minimax_m3_index_decode_score.py` added +429/-0
  - tests: `tests/unittest/_torch/attention/sparse/test_minimax_m3_index_decode_score.py` added +408/-0; `tests/microbenchmarks/minimax_m3_index_decode_score.py` added +114/-0
- Risk and verification: The diff ships test coverage in `tests/microbenchmarks/minimax_m3_index_decode_score.py`, `tests/unittest/_torch/attention/sparse/test_minimax_m3_dense_decode.py`, `tests/unittest/_torch/attention/sparse/test_minimax_m3_index_decode_score.py`, `tests/unittest/_torch/attention/sparse/test_minimax_m3_sparse_attn_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18154 - [None][perf] Histogram top-k for MiniMax-M3 block selector

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18154
- Status/date: merged / 2026-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu`; associated commits `682fa40d2711`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +702/-49, 848 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu` modified +464/-48 (512 lines); hunks: -1,5 +1,6; -15,13 +16,20.
- Code diff details:
  - `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu` modified +464/-48 (512 lines); hunks: -1,5 +1,6; -15,13 +16,20
- Key code excerpts:

```diff
diff -- cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu
@@ -1,5 +1,6 @@
+ * SPDX-FileCopyrightText: Copyright (c) 2021 NAVER Corp. Authored by CLOVA.
@@ -15,13 +16,20 @@
+// The histogram select in the second half of this file is derived from
+// TRT-LLM's own kernels/indexerTopK.cu (topKPerRowJob and its helpers), which
+// carries the NAVER/CLOVA copyright above; see the comment on that section for
+// what this port changes.
```

- Extracted files (not manually reviewed):
  - runtime: `cpp/tensorrt_llm/kernels/minimaxM3SelectBlocks.cu` modified +464/-48
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/attention/sparse/test_minimax_m3_msa_selector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18416 - [None][test] Add MiniMax-M3 disaggregated perf recipes to QA multi-node list

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18416
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml`; associated commits `36808bd8123d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +805/-0, 816 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +201/-0 (201 lines); hunks: -0,0 +1,201; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml` added +200/-0 (200 lines); hunks: -0,0 +1,200; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` added +199/-0 (199 lines); hunks: -0,0 +1,199; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +199/-0 (199 lines); hunks: -0,0 +1,199.
- Code diff details:
  - `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +201/-0 (201 lines); hunks: -0,0 +1,201
  - `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml` added +200/-0 (200 lines); hunks: -0,0 +1,200
  - `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` added +199/-0 (199 lines); hunks: -0,0 +1,199
  - `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +199/-0 (199 lines); hunks: -0,0 +1,199
- Key code excerpts:

```diff
diff -- tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml
@@ -0,0 +1,201 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml
@@ -0,0 +1,200 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml
@@ -0,0 +1,199 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +201/-0; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml` added +200/-0; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` added +199/-0; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +199/-0
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/qa/llm_perf_multinode.txt`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17238 - [None][perf] Optimize MiniMax-M3 MXFP8 GEMMs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17238
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`; associated commits `d147336b7a99`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1727/-90, 2083 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +10/-2 (12 lines); hunks: -86,6 +86,7; -200,7 +201,9 @@ def get_sparse_layer_ids(text_config: PretrainedConfig) -> T...; symbols: get_sparse_layer_ids, get_sparse_disable_index_value_layer_ids, _forward_attention_core, __init__, touching `get_sparse_layer_ids, get_sparse_disable_index_value_layer_ids, _forward_attention_core`; `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +14/-0 (14 lines); hunks: -101,6 +101,20 @@ If you don't have access to the source code locally, you ca....
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +10/-2 (12 lines); hunks: -86,6 +86,7; -200,7 +201,9 @@ def get_sparse_layer_ids(text_config: PretrainedConfig) -> T...; symbols: get_sparse_layer_ids, get_sparse_disable_index_value_layer_ids, _forward_attention_core, __init__
  - `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +14/-0 (14 lines); hunks: -101,6 +101,20 @@ If you don't have access to the source code locally, you ca...
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -86,6 +86,7 @@
@@ -200,7 +201,9 @@ def get_sparse_layer_ids(text_config: PretrainedConfig) -> Tuple[List[int], List
-def get_sparse_disable_index_value_layer_ids(text_config: PretrainedConfig) -> List[int]:
+def get_sparse_disable_index_value_layer_ids(
+    text_config: PretrainedConfig,
+) -> List[int]:
@@ -1402,7 +1405,8 @@ def _forward_attention_core(
diff -- docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md
@@ -101,6 +101,20 @@ If you don't have access to the source code locally, you can manually create the
+For MXFP8 checkpoints, TensorRT LLM selects the GEMM backend automatically.
+`TRTLLM_MXFP8_GEMM_BACKEND` is an advanced override for debugging and
+performance experiments:
+* `trtllm` uses the native TensorRT LLM GEMM for eager execution and CUDA graphs.
+* `flashinfer` forces FlashInfer for eligible captured decode CUDA graphs; eager,
+  context/prefill, and piecewise CUDA-graph execution remain on the native GEMM.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +10/-2
  - docs: `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +14/-0
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/integration/test_lists/test-db/l0_b300.yml`, `tests/unittest/_torch/executor/test_pytorch_model_engine_warmup.py`, `tests/unittest/_torch/modules/test_mxfp8_linear.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18466 - [None][fix] Support MiniMax-M3 vision meta init

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18466
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`, `tests/unittest/_torch/models/test_minimax_m3_vl.py`; associated commits `6507185b02a1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +44/-3, 83 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +25/-3 (28 lines); hunks: -1181,6 +1181,22 @@ def forward(self, hidden_states: torch.Tensor) -> torch.T...; -1192,9 +1208,13 @@ def __init__(self, config: CLIPVisionConfig, dtype: torch...; symbols: forward, _MiniMaxVLCheckpointLayerNorm, reset_parameters, MiniMaxVLEncoderLayer, touching `forward, _MiniMaxVLCheckpointLayerNorm, reset_parameters`; `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +19/-0 (19 lines); hunks: -47,6 +47,7; -232,6 +233,24 @@ def test_minimax_vl_vision_model_param_shapes_match_checkpo...; symbols: test_minimax_vl_vision_model_param_shapes_match_checkpoint, test_minimax_vl_vision_model_supports_meta_init, touching `test_minimax_vl_vision_model_param_shapes_match_checkpoint, test_minimax_vl_vision_model_supports_meta_init`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +25/-3 (28 lines); hunks: -1181,6 +1181,22 @@ def forward(self, hidden_states: torch.Tensor) -> torch.T...; -1192,9 +1208,13 @@ def __init__(self, config: CLIPVisionConfig, dtype: torch...; symbols: forward, _MiniMaxVLCheckpointLayerNorm, reset_parameters, MiniMaxVLEncoderLayer
  - `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +19/-0 (19 lines); hunks: -47,6 +47,7; -232,6 +233,24 @@ def test_minimax_vl_vision_model_param_shapes_match_checkpo...; symbols: test_minimax_vl_vision_model_param_shapes_match_checkpoint, test_minimax_vl_vision_model_supports_meta_init
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py
@@ -1181,6 +1181,22 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+class _MiniMaxVLCheckpointLayerNorm(nn.LayerNorm):
+    """LayerNorm whose checkpoint-backed affine tensors support meta init.
+    ``MetaInitMode`` redirects empty parameter allocations to ``meta`` but
+    rejects the ``fill_`` calls made by ``LayerNorm.reset_parameters``. Every
+    affine tensor in the M3 vision tower is loaded from the checkpoint, so its
+    reset can be skipped only while the parameter is meta. Normal CPU and CUDA
diff -- tests/unittest/_torch/models/test_minimax_m3_vl.py
@@ -47,6 +47,7 @@
+from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
@@ -232,6 +233,24 @@ def test_minimax_vl_vision_model_param_shapes_match_checkpoint():
+def test_minimax_vl_vision_model_supports_meta_init():
+    config_dict = _make_vision_config_dict()
+    config_dict["num_hidden_layers"] = 2
+    cfg = CLIPVisionConfig.from_dict_or_obj(config_dict)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +25/-3
  - tests: `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +19/-0
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/models/test_minimax_m3_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17374 - [None][fix] Use HND mapping for MiniMax-M3 MSA KV cache

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17374
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py`; associated commits `8da2ed1961d7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +132/-34, 361 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` modified +105/-27 (132 lines); hunks: -26,6 +26,8; -93,13 +95,35 @@ def test_v2_disagg_role_mapper_kind_defaults() -> None:; symbols: test_v2_disagg_role_mapper_kind_defaults, test_minimax_disagg_role_mapper_kinds, fake_base_init, test_minimax_kv_pool_mapping_offset_ignores_layer_grouping_order, touching `test_v2_disagg_role_mapper_kind_defaults, test_minimax_disagg_role_mapper_kinds, fake_base_init`; `tensorrt_llm/_torch/attention_backend/sparse/minimax_m3/cache_manager.py` modified +22/-4 (26 lines); hunks: -155,6 +155,8 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):; -171,6 +173,8 @@ def __init__(; symbols: MiniMaxM3KVCacheManagerV2, __init__, _extra_buffers_per_layer, get_disagg_role_mapper_kinds, touching `MiniMaxM3KVCacheManagerV2, __init__, _extra_buffers_per_layer`; `tensorrt_llm/_torch/disaggregation/resource/page.py` modified +2/-1 (3 lines); hunks: -40,7 +40,7 @@ class MapperKind(IntEnum):; -70,6 +70,7 @@ class MapperKind(IntEnum):; symbols: MapperKind, exists, touching `MapperKind, exists`; `tensorrt_llm/_torch/pyexecutor/kv_cache_manager_v2.py` modified +2/-1 (3 lines); hunks: -2111,7 +2111,8 @@ def get_disagg_role_mapper_kinds(self) -> dict[DataRole, M...; symbols: get_disagg_role_mapper_kinds, touching `get_disagg_role_mapper_kinds`.
- Code diff details:
  - `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` modified +105/-27 (132 lines); hunks: -26,6 +26,8; -93,13 +95,35 @@ def test_v2_disagg_role_mapper_kind_defaults() -> None:; symbols: test_v2_disagg_role_mapper_kind_defaults, test_minimax_disagg_role_mapper_kinds, fake_base_init, test_minimax_kv_pool_mapping_offset_ignores_layer_grouping_order
  - `tensorrt_llm/_torch/attention_backend/sparse/minimax_m3/cache_manager.py` modified +22/-4 (26 lines); hunks: -155,6 +155,8 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):; -171,6 +173,8 @@ def __init__(; symbols: MiniMaxM3KVCacheManagerV2, __init__, _extra_buffers_per_layer, get_disagg_role_mapper_kinds
  - `tensorrt_llm/_torch/disaggregation/resource/page.py` modified +2/-1 (3 lines); hunks: -40,7 +40,7 @@ class MapperKind(IntEnum):; -70,6 +70,7 @@ class MapperKind(IntEnum):; symbols: MapperKind, exists
  - `tensorrt_llm/_torch/pyexecutor/kv_cache_manager_v2.py` modified +2/-1 (3 lines); hunks: -2111,7 +2111,8 @@ def get_disagg_role_mapper_kinds(self) -> dict[DataRole, M...; symbols: get_disagg_role_mapper_kinds
- Key code excerpts:

```diff
diff -- tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py
@@ -26,6 +26,8 @@
+from types import SimpleNamespace
+from typing import Any
@@ -93,13 +95,35 @@ def test_v2_disagg_role_mapper_kind_defaults() -> None:
-def test_minimax_disagg_role_mapper_kinds() -> None:
-    manager = object.__new__(MiniMaxM3KVCacheManagerV2)
+@pytest.mark.parametrize(
diff -- tensorrt_llm/_torch/attention_backend/sparse/minimax_m3/cache_manager.py
@@ -155,6 +155,8 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):
+    _main_kv_mapper_kind = MapperKind.NHD
@@ -171,6 +173,8 @@ def __init__(
+        implementation = getattr(sparse_attention_config, "implementation", "triton")
+        self._main_kv_mapper_kind = MapperKind.HND if implementation == "msa" else MapperKind.NHD
@@ -249,12 +253,16 @@ def _extra_buffers_per_layer(self, *, tokens_per_block):
-        """Declare MiniMax M3's token-major K/V and replicated index-K."""
diff -- tensorrt_llm/_torch/disaggregation/resource/page.py
@@ -40,7 +40,7 @@ class MapperKind(IntEnum):
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` modified +105/-27
  - runtime: `tensorrt_llm/_torch/attention_backend/sparse/minimax_m3/cache_manager.py` modified +22/-4; `tensorrt_llm/_torch/disaggregation/resource/page.py` modified +2/-1; `tensorrt_llm/_torch/pyexecutor/kv_cache_manager_v2.py` modified +2/-1
- Risk and verification: The diff ships test coverage in `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py`, `tests/unittest/disaggregated/test_pool_matching.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18611 - [None][perf] Wire in custom decode kernels for MinimaxM3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18611
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/__init__.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/__init__.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_utils.py` and 16 files; associated commits `b7681d7f96ef`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +2389/-794, 4024 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +595/-366 (961 lines); hunks: -5,7 +5,8; -18,37 +19,43; symbols: _cache_device, _worst_case_proxy_max_k_tiles, _MsaGraphSafePlan, MsaDecodeSpan, touching `_cache_device, _worst_case_proxy_max_k_tiles, _MsaGraphSafePlan`; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +673/-25 (698 lines); hunks: -9,6 +9,7; -19,15 +20,19; symbols: test_msa_package_availability_installs_cutlass_compatibility_aliases, test_msa_import_preserves_cute_compile_option_selection, test_msa_metadata_rejects_undersized_max_score_buffer, _RecordingBuffers, touching `test_msa_package_availability_installs_cutlass_compatibility_aliases, test_msa_import_preserves_cute_compile_option_selection, test_msa_metadata_rejects_undersized_max_score_buffer`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py` modified +172/-33 (205 lines); hunks: -18,7 +18,7; -155,6 +155,33 @@ def _proxy_max_score(; symbols: _proxy_max_score, _combined_topk_table, _group_max_reduce, select_blocks, touching `_proxy_max_score, _combined_topk_table, _group_max_reduce`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` renamed +130/-21 (151 lines); hunks: -3,9 +3,9; -21,7 +21,7; symbols: _counter_size, _device_index, _counter_buffer, _workspace, touching `_counter_size, _device_index, _counter_buffer`.
- Code diff details:
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +595/-366 (961 lines); hunks: -5,7 +5,8; -18,37 +19,43; symbols: _cache_device, _worst_case_proxy_max_k_tiles, _MsaGraphSafePlan, MsaDecodeSpan
  - `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +673/-25 (698 lines); hunks: -9,6 +9,7; -19,15 +20,19; symbols: test_msa_package_availability_installs_cutlass_compatibility_aliases, test_msa_import_preserves_cute_compile_option_selection, test_msa_metadata_rejects_undersized_max_score_buffer, _RecordingBuffers
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py` modified +172/-33 (205 lines); hunks: -18,7 +18,7; -155,6 +155,33 @@ def _proxy_max_score(; symbols: _proxy_max_score, _combined_topk_table, _group_max_reduce, select_blocks
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` renamed +130/-21 (151 lines); hunks: -3,9 +3,9; -21,7 +21,7; symbols: _counter_size, _device_index, _counter_buffer, _workspace
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +64/-34 (98 lines); hunks: -25,7 +25,7; -308,24 +308,15 @@ def get_index_v_buffer(self, layer_idx: int) -> Optional[t...; symbols: get_index_v_buffer, has_index_value, get_buffers, _kv_slot_geometry
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py
@@ -5,7 +5,8 @@
-  * The main sparse GQA runs through the registered MsaSparseGqaFmha.
+  * The main attention runs through the registered MsaPrefillFmha for context
+    rows and MsaDecodeFmha for generation rows.
@@ -18,37 +19,43 @@
-module scope. This is cycle-free because the fmha registry defers its
-MsaSparseGqaFmha import (see fmha/registry.py), so trtllm's import chain does
diff -- tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py
@@ -9,6 +9,7 @@
+import weakref
@@ -19,15 +20,19 @@
-from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_utils import msa_paged_kv
+from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
+    MSA_REQUIRED_TOPK,
+    msa_paged_kv,
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py
@@ -18,7 +18,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +595/-366; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py` modified +172/-33; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` renamed +130/-21; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +64/-34; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_utils.py` renamed +54/-2; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/paged_cache.py` added +49/-0
  - tests: `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +673/-25
- Risk and verification: The diff ships test coverage in `tests/microbenchmarks/minimax_m3_index_decode_score.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_dense_decode.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_index_decode_score.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_msa_selector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18733 - [TRTLLM-16194][feat] Add MiniMax H3 support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18733
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/minimax-h3-bf16-1gpu.yaml`, `examples/visual_gen/configs/minimax-h3-fp8-blockwise-1gpu.yaml`, `examples/visual_gen/models/minimax_h3.py`, `tensorrt_llm/_torch/visual_gen/models/minimax_h3/__init__.py`, `tensorrt_llm/_torch/visual_gen/models/minimax_h3/packing.py` and 11 files; associated commits `61154e9f3f8d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +5367/-76, 5899 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py` added +877/-0 (877 lines); hunks: -0,0 +1,877; symbols: MiniMaxH3TransformerOutput, MiniMaxH3StaticContext, sequence_length, apply_minimax_h3_rotary_emb, touching `MiniMaxH3TransformerOutput, MiniMaxH3StaticContext, sequence_length`; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` added +824/-0 (824 lines); hunks: -0,0 +1,824; symbols: _component_skipped, _load_keyframe_image, _check_denoise_step, MiniMaxH3Pipeline, touching `_component_skipped, _load_keyframe_image, _check_denoise_step`; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/packing.py` added +418/-0 (418 lines); hunks: -0,0 +1,418; symbols: MiniMaxH3PackedSequence, resolve_canvas_size, align_num_frames, video_latent_num_frames, touching `MiniMaxH3PackedSequence, resolve_canvas_size, align_num_frames`; `examples/visual_gen/models/minimax_h3.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: main, touching `main`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py` added +877/-0 (877 lines); hunks: -0,0 +1,877; symbols: MiniMaxH3TransformerOutput, MiniMaxH3StaticContext, sequence_length, apply_minimax_h3_rotary_emb
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` added +824/-0 (824 lines); hunks: -0,0 +1,824; symbols: _component_skipped, _load_keyframe_image, _check_denoise_step, MiniMaxH3Pipeline
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/packing.py` added +418/-0 (418 lines); hunks: -0,0 +1,418; symbols: MiniMaxH3PackedSequence, resolve_canvas_size, align_num_frames, video_latent_num_frames
  - `examples/visual_gen/models/minimax_h3.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: main
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/__init__.py` added +22/-0 (22 lines); hunks: -0,0 +1,22
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py
@@ -0,0 +1,877 @@
+# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py
@@ -0,0 +1,824 @@
+# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
diff -- tensorrt_llm/_torch/visual_gen/models/minimax_h3/packing.py
@@ -0,0 +1,418 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py` added +877/-0; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` added +824/-0; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/packing.py` added +418/-0; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/__init__.py` added +22/-0; `tensorrt_llm/_torch/visual_gen/models/__init__.py` modified +2/-0
  - docs: `examples/visual_gen/models/minimax_h3.py` added +68/-0; `examples/visual_gen/configs/minimax-h3-bf16-1gpu.yaml` added +20/-0; `examples/visual_gen/configs/minimax-h3-fp8-blockwise-1gpu.yaml` added +20/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/examples/visual_gen/test_minimax_h3_e2e.py`, `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/integration/test_lists/test-db/l0_cpu.yml`, `tests/unittest/_torch/visual_gen/test_cosmos3_edge.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18872 - [TRTLLM-14093][feat] Eagle3 support for MiniMax-M3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18872
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/triton_metadata.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` and 6 files; associated commits `a8ac7e5bccb9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +1101/-149, 1777 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +59/-47 (106 lines); hunks: -64,16 +64,12; -1211,7 +1207,14 @@ def _sdpa_dense_attention_core(; symbols: _sdpa_dense_attention_core, forward, touching `_sdpa_dense_attention_core, forward`; `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` modified +2/-0 (2 lines); hunks: -184,6 +184,8 @@ def test_load_weights_accepts_base_mapper_without_params_map...; symbols: test_load_weights_accepts_base_mapper_without_params_map, touching `test_load_weights_accepts_base_mapper_without_params_map`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +220/-23 (243 lines); hunks: -17,6 +17,11; -134,6 +139,14 @@ class MiniMaxM3MsaSparseAttentionMetadata(TrtllmAttentionMe...; symbols: MiniMaxM3MsaSparseAttentionMetadata, __post_init__, as_pinned_int32, touching `MiniMaxM3MsaSparseAttentionMetadata, __post_init__, as_pinned_int32`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +206/-9 (215 lines); hunks: -20,7 +20,8; -39,6 +40,10; symbols: set_index_v, shared_draft_layer_count, derive_shared_draft_layout, extend_attention_op_pools_for_shared_draft_layers, touching `set_index_v, shared_draft_layer_count, derive_shared_draft_layout`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +59/-47 (106 lines); hunks: -64,16 +64,12; -1211,7 +1207,14 @@ def _sdpa_dense_attention_core(; symbols: _sdpa_dense_attention_core, forward
  - `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` modified +2/-0 (2 lines); hunks: -184,6 +184,8 @@ def test_load_weights_accepts_base_mapper_without_params_map...; symbols: test_load_weights_accepts_base_mapper_without_params_map
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +220/-23 (243 lines); hunks: -17,6 +17,11; -134,6 +139,14 @@ class MiniMaxM3MsaSparseAttentionMetadata(TrtllmAttentionMe...; symbols: MiniMaxM3MsaSparseAttentionMetadata, __post_init__, as_pinned_int32
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +206/-9 (215 lines); hunks: -20,7 +20,8; -39,6 +40,10; symbols: set_index_v, shared_draft_layer_count, derive_shared_draft_layout, extend_attention_op_pools_for_shared_draft_layers
  - `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +197/-1 (198 lines); hunks: -192,9 +192,12 @@ def test_msa_metadata_rejects_undersized_max_score_buffer():; -417,6 +420,31 @@ def test_msa_paged_hnd_input_materializes_unaligned_outer_s...; symbols: test_msa_metadata_rejects_undersized_max_score_buffer, test_msa_paged_hnd_input_materializes_unaligned_outer_stride, test_per_token_valid_blocks_multi_token_decode, test_msa_index_k_uses_hnd_cache_view_and_writer
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -64,16 +64,12 @@
+from ..speculative import SpecMetadata
-from .modeling_utils import (
-    DecoderModel,
-    DecoderModelForCausalLM,
-    ModelConfig,
-    filter_weights,
diff -- tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py
@@ -184,6 +184,8 @@ def test_load_weights_accepts_base_mapper_without_params_map() -> None:
+    # Set by SpecDecOneEngineForCausalLM.__init__, which this test bypasses.
+    model.spec_config = None
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py
@@ -17,6 +17,11 @@
+  * With Eagle3 a decode row has 1 + draft_len query tokens. Slots and
+    valid-block counts are per token, and the decode kernels take that uniform
+    query length from msa_decode_span. on_update_kv_lens re-derives the
+    per-request lengths, the slots and the counts after the overlap scheduler
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +59/-47; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +220/-23; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +206/-9; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/triton_metadata.py` modified +107/-65
  - tests: `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` modified +2/-0; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +197/-1; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` added +175/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18614 - [None][perf] Fuse MiniMax-M3 MSA per-layer KV-cache writes into one kernel

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18614
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_utils.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`; associated commits `86669b1a3b84`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +399/-8, 488 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +16/-2 (18 lines); hunks: -1398,20 +1398,34 @@ def _msa_attention_core(; symbols: _msa_attention_core, _sparse_forward, touching `_msa_attention_core, _sparse_forward`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py` added +173/-0 (173 lines); hunks: -0,0 +1,173; symbols: _fused_paged_scatter_kernel, _row_stride_if_fusable, fused_write_layer_caches, touching `_fused_paged_scatter_kernel, _row_stride_if_fusable, fused_write_layer_caches`; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +143/-2 (145 lines); hunks: -4,8 +4,10; -20,10 +22,16; symbols: test_on_update_kv_lens_is_a_noop_without_speculative_decoding, test_fused_scatter_matches_reference, test_msa_attention_core_owns_the_cache_write, FakeBackend, touching `test_on_update_kv_lens_is_a_noop_without_speculative_decoding, test_fused_scatter_matches_reference, test_msa_attention_core_owns_the_cache_write`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +62/-3 (65 lines); hunks: -1208,20 +1208,74 @@ def support_fused_rope(cls) -> bool:; -1254,13 +1308,18 @@ def run_indexer(; symbols: support_fused_rope, write_layer_caches, run_indexer, touching `support_fused_rope, write_layer_caches, run_indexer`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +16/-2 (18 lines); hunks: -1398,20 +1398,34 @@ def _msa_attention_core(; symbols: _msa_attention_core, _sparse_forward
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py` added +173/-0 (173 lines); hunks: -0,0 +1,173; symbols: _fused_paged_scatter_kernel, _row_stride_if_fusable, fused_write_layer_caches
  - `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +143/-2 (145 lines); hunks: -4,8 +4,10; -20,10 +22,16; symbols: test_on_update_kv_lens_is_a_noop_without_speculative_decoding, test_fused_scatter_matches_reference, test_msa_attention_core_owns_the_cache_write, FakeBackend
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +62/-3 (65 lines); hunks: -1208,20 +1208,74 @@ def support_fused_rope(cls) -> bool:; -1254,13 +1308,18 @@ def run_indexer(; symbols: support_fused_rope, write_layer_caches, run_indexer
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_utils.py` modified +5/-1 (6 lines); hunks: -140,7 +140,11 @@ def write_msa_phase_kv(; symbols: write_msa_phase_kv
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -1398,20 +1398,34 @@ def _msa_attention_core(
+        This layer owns the cache write: write_layer_caches stores the
+        new-token K/V (and, on the bf16 indexer path, index-K) in one launch
+        before the indexer's proxy pass reads the index-K cache. forward()
+        then receives k=v=None, which is the backend's contract for "K/V are
+        already resident", so neither FMHA phase writes them again.
+            # On the FP8 indexer path idx_k is None: the fused producer already
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py
@@ -0,0 +1,173 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Fused paged-cache scatter for the MiniMax-M3 MSA backend.
+One Triton launch writes a layer's new-token main K, main V, and (sparse
+layers) index-K into their paged HND caches at the step's write slots.
+The legacy path costs three aten advanced-indexing writes per layer plus
diff -- tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py
@@ -4,8 +4,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +16/-2; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py` added +173/-0; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +62/-3; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_utils.py` modified +5/-1
  - tests: `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +143/-2
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18605 - [None][feat] Support MiniMax-M3 in MegaMoE CuTeDSL

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18605
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py`; associated commits `65804bfcede1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +604/-32, 1069 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +144/-0 (144 lines); hunks: -38,9 +38,12; -52,10 +55,12; symbols: _M3CompositionGate, forward, _M3CompositionExperts, __init__, touching `_M3CompositionGate, forward, _M3CompositionExperts`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +25/-4 (29 lines); hunks: -63,6 +63,7; -77,6 +78,12; symbols: _moe_routed_output_is_global, __init__, _compute_shared_output, touching `_moe_routed_output_is_global, __init__, _compute_shared_output`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +144/-0 (144 lines); hunks: -38,9 +38,12; -52,10 +55,12; symbols: _M3CompositionGate, forward, _M3CompositionExperts, __init__
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +25/-4 (29 lines); hunks: -63,6 +63,7; -77,6 +78,12; symbols: _moe_routed_output_is_global, __init__, _compute_shared_output
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -38,9 +38,12 @@
+    MiniMaxM3DecoderLayer,
+    MiniMaxM3MoE,
+    _moe_routed_output_is_global,
@@ -52,10 +55,12 @@
+from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind
+from tensorrt_llm._torch.utils import AuxStreamType, EventType
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -63,6 +63,7 @@
+from ..moe.fused_moe.interface import MoESchedulerKind
@@ -77,6 +78,12 @@
+def _moe_routed_output_is_global(experts: nn.Module) -> bool:
+    """Return whether the selected MoE backend performs fused communication."""
+    backend = getattr(experts, "backend", experts)
+    return getattr(backend, "scheduler_kind", None) == MoESchedulerKind.FUSED_COMM
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +144/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +25/-4
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/integration/test_lists/test-db/l0_cpu.yml`, `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/moe/moe_test_utils.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19298 - [None][fix] Align MiniMax-M3 composition test fixtures with MoE interfaces

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19298
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/models/test_minimax_m3.py`; associated commits `e19b5e3e7002`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +3/-1, 18 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +2/-1 (3 lines); hunks: -92,7 +92,8 @@ def forward(; symbols: forward, _M3CompositionShared, touching `forward, _M3CompositionShared`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +2/-1 (3 lines); hunks: -92,7 +92,8 @@ def forward(; symbols: forward, _M3CompositionShared
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -92,7 +92,8 @@ def forward(
-    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+    def forward(self, hidden_states: torch.Tensor, lora_params: dict | None = None) -> torch.Tensor:
+        del lora_params
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +2/-1
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/peft/test_moe_lora_model_path.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18205 - [None][perf] Fuse MiniMax-M3 QKV and index projection

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18205
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_horizontal_producer.py` and 6 files; associated commits `b069d2e4acec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +2362/-63, 2920 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +534/-40 (574 lines); hunks: -47,6 +47,7; -84,6 +85,169 @@ def _moe_routed_output_is_global(experts: nn.Module) -> bool:; symbols: _moe_routed_output_is_global, MiniMaxM3QKVIndexerLinear, __init__, _shard_geometry, touching `_moe_routed_output_is_global, MiniMaxM3QKVIndexerLinear, __init__`; `tests/unittest/_torch/models/test_minimax_m3.py` modified +562/-10 (572 lines); hunks: -31,17 +31,28; -53,6 +64,7; symbols: test_validate_sparse_attention_runtime_config_accepts_minimax_m3, test_validate_fused_projection_requires_fp8_main_kv_cache, test_fused_qkv_index_projection_preserves_index_head_groups, test_minimax_m3_uses_one_engine_speculative_base, touching `test_validate_sparse_attention_runtime_config_accepts_minimax_m3, test_validate_fused_projection_requires_fp8_main_kv_cache, test_fused_qkv_index_projection_preserves_index_head_groups`; `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_horizontal_producer.py` added +357/-0 (357 lines); hunks: -0,0 +1,357; symbols: _rope_cache, _main_cache, _index_cache, _assert_fp8_within_one_ulp, touching `_rope_cache, _main_cache, _index_cache`; `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_main_kv_insert.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: _reference, _strided_kv_cache, _inputs, _run, touching `_reference, _strided_kv_cache, _inputs`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +534/-40 (574 lines); hunks: -47,6 +47,7; -84,6 +85,169 @@ def _moe_routed_output_is_global(experts: nn.Module) -> bool:; symbols: _moe_routed_output_is_global, MiniMaxM3QKVIndexerLinear, __init__, _shard_geometry
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +562/-10 (572 lines); hunks: -31,17 +31,28; -53,6 +64,7; symbols: test_validate_sparse_attention_runtime_config_accepts_minimax_m3, test_validate_fused_projection_requires_fp8_main_kv_cache, test_fused_qkv_index_projection_preserves_index_head_groups, test_minimax_m3_uses_one_engine_speculative_base
  - `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_horizontal_producer.py` added +357/-0 (357 lines); hunks: -0,0 +1,357; symbols: _rope_cache, _main_cache, _index_cache, _assert_fp8_within_one_ulp
  - `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_main_kv_insert.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: _reference, _strided_kv_cache, _inputs, _run
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py` modified +39/-1 (40 lines); hunks: -32,12 +32,39; -47,6 +74,7 @@ class MiniMaxM3SparseParams(SparseParams):; symbols: index_head_range, MiniMaxM3SparseParams, indices_block_size, _shard
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -47,6 +47,7 @@
+from ..attention.backends.sparse.minimax_m3.common import index_head_range
@@ -84,6 +85,169 @@ def _moe_routed_output_is_global(experts: nn.Module) -> bool:
+class MiniMaxM3QKVIndexerLinear(Linear):
+    """Five-way MiniMax-M3 projection with vLLM-compatible TP sharding.
+    Each rank emits ``[Q | K | V | index-Q | index-K]``. Q follows normal
+    attention head sharding, K/V/index-Q follow KV-head sharding (including
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -31,17 +31,28 @@
+import tensorrt_llm._torch.models.modeling_minimaxm3 as modeling_minimaxm3
+from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import (
+    MiniMaxM3SparseConfig,
+    MiniMaxM3SparseMetadataParams,
+    MiniMaxM3SparseParams,
+    index_head_range,
diff -- tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_horizontal_producer.py
@@ -0,0 +1,357 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +534/-40; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py` modified +39/-1; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +6/-5
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +562/-10; `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_horizontal_producer.py` added +357/-0; `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_main_kv_insert.py` added +189/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`, `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/integration/test_lists/test-db/l0_cpu.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19288 - [None][test] Cover MiniMax-M3 C++ NIXL bounce

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19288
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`; associated commits `0921d98862a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +387/-30, 581 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +89/-5 (94 lines); hunks: -32,7 +32,10; -158,7 +161,7 @@ def fake_base_init(self, *args, **kwargs) -> None:; symbols: fake_base_init, fake_get_index_k_buffer, test_index_k_views_are_fullgraph_safe, touching `fake_base_init, fake_get_index_k_buffer, test_index_k_views_are_fullgraph_safe`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +17/-16 (33 lines); hunks: -335,10 +335,22 @@ def __init__(; -477,24 +489,13 @@ def _torch_dtype_for_index_cache(self) -> torch.dtype:; symbols: __init__, _torch_dtype_for_index_cache, get_index_k_buffer, get_index_v_buffer, touching `__init__, _torch_dtype_for_index_cache, get_index_k_buffer`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +1/-1 (2 lines); hunks: -1071,7 +1071,7 @@ def _build_msa_fields(self) -> None:; symbols: _build_msa_fields, msa_idx_k_cache, msa_write_idx_k, touching `_build_msa_fields, msa_idx_k_cache, msa_write_idx_k`.
- Code diff details:
  - `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +89/-5 (94 lines); hunks: -32,7 +32,10; -158,7 +161,7 @@ def fake_base_init(self, *args, **kwargs) -> None:; symbols: fake_base_init, fake_get_index_k_buffer, test_index_k_views_are_fullgraph_safe
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +17/-16 (33 lines); hunks: -335,10 +335,22 @@ def __init__(; -477,24 +489,13 @@ def _torch_dtype_for_index_cache(self) -> torch.dtype:; symbols: __init__, _torch_dtype_for_index_cache, get_index_k_buffer, get_index_v_buffer
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +1/-1 (2 lines); hunks: -1071,7 +1071,7 @@ def _build_msa_fields(self) -> None:; symbols: _build_msa_fields, msa_idx_k_cache, msa_write_idx_k
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py
@@ -32,7 +32,10 @@
-from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_backend import MsaDecodeSpan
+from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_backend import (
+    MiniMaxM3MsaSparseAttentionMetadata,
+    MsaDecodeSpan,
+)
@@ -158,7 +161,7 @@ def fake_base_init(self, *args, **kwargs) -> None:
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py
@@ -335,10 +335,22 @@ def __init__(
+        # Resolve the zero-copy index-K views eagerly. The V2 pool geometry
+        # stays fixed for this manager's lifetime, but resolving it calls
+        # nanobind methods that Dynamo cannot trace from the fused FP8 indexer.
+        kv_layout = self._main_kv_layout_name()
+        self._index_k_buffers: dict[int, Optional[torch.Tensor]] = {}
+            self._index_k_buffers[layer_idx] = super().get_index_k_buffer(
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py
@@ -1071,7 +1071,7 @@ def _build_msa_fields(self) -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +89/-5
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +17/-16; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_disaggregated_serving.py`, `tests/integration/test_lists/test-db/l0_dgx_b200_m3_6gpu.yml`, `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19423 - [None][perf] Extend MiniMax-M3 piecewise CUDA graphs coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19423
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/multi_gpu/test_minimax_m3_piecewise.py`; associated commits `e293b6ad4cc3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +1883/-143, 2740 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +367/-32 (399 lines); hunks: -23,23 +23,37; -417,7 +431,8 @@ def _dispatch_attention_backend(self, q, k, v, idx_q, idx_k,...; symbols: _dispatch_attention_backend, test_piecewise_projection_fake_preserves_padded_hidden_rows, test_piecewise_fused_projection_preserves_input_token_dimension, fake_boundary, touching `_dispatch_attention_backend, test_piecewise_projection_fake_preserves_padded_hidden_rows, test_piecewise_fused_projection_preserves_input_token_dimension`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +114/-24 (138 lines); hunks: -838,6 +838,54 @@ def _minimax_m3_qkv_index_proj_fake(; -852,11 +900,10 @@ def minimax_m3_attn_custom_op_inplace(; symbols: _minimax_m3_qkv_index_proj_fake, minimax_m3_fused_sparse_qkv_producer, _minimax_m3_fused_sparse_qkv_producer_fake, minimax_m3_attn_custom_op_inplace, touching `_minimax_m3_qkv_index_proj_fake, minimax_m3_fused_sparse_qkv_producer, _minimax_m3_fused_sparse_qkv_producer_fake`; `tests/unittest/_torch/multi_gpu/test_minimax_m3_piecewise.py` added +196/-0 (196 lines); hunks: -0,0 +1,196; symbols: _run_empty_adp_rank, producer, test_minimax_m3_piecewise_empty_adp_rank_preserves_caches, touching `_run_empty_adp_rank, producer, test_minimax_m3_piecewise_empty_adp_rank_preserves_caches`; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +88/-5 (93 lines); hunks: -39,6 +39,54; -272,6 +320,36 @@ def test_msa_buffers_include_graph_stable_block_table():; symbols: test_msa_metadata_clears_padded_cache_slot_tail, test_msa_package_availability_installs_cutlass_compatibility_aliases, test_msa_buffers_include_graph_stable_block_table, test_msa_buffers_stage_local_cache_views, touching `test_msa_metadata_clears_padded_cache_slot_tail, test_msa_package_availability_installs_cutlass_compatibility_aliases, test_msa_buffers_include_graph_stable_block_table`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +367/-32 (399 lines); hunks: -23,23 +23,37; -417,7 +431,8 @@ def _dispatch_attention_backend(self, q, k, v, idx_q, idx_k,...; symbols: _dispatch_attention_backend, test_piecewise_projection_fake_preserves_padded_hidden_rows, test_piecewise_fused_projection_preserves_input_token_dimension, fake_boundary
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +114/-24 (138 lines); hunks: -838,6 +838,54 @@ def _minimax_m3_qkv_index_proj_fake(; -852,11 +900,10 @@ def minimax_m3_attn_custom_op_inplace(; symbols: _minimax_m3_qkv_index_proj_fake, minimax_m3_fused_sparse_qkv_producer, _minimax_m3_fused_sparse_qkv_producer_fake, minimax_m3_attn_custom_op_inplace
  - `tests/unittest/_torch/multi_gpu/test_minimax_m3_piecewise.py` added +196/-0 (196 lines); hunks: -0,0 +1,196; symbols: _run_empty_adp_rank, producer, test_minimax_m3_piecewise_empty_adp_rank_preserves_caches
  - `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +88/-5 (93 lines); hunks: -39,6 +39,54; -272,6 +320,36 @@ def test_msa_buffers_include_graph_stable_block_table():; symbols: test_msa_metadata_clears_padded_cache_slot_tail, test_msa_package_availability_installs_cutlass_compatibility_aliases, test_msa_buffers_include_graph_stable_block_table, test_msa_buffers_stage_local_cache_views
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +17/-0 (17 lines); hunks: -152,6 +152,9 @@ class MiniMaxM3MsaSparseAttentionMetadata(TrtllmAttentionMet...; -399,6 +402,14 @@ def _create_msa_buffers(self) -> None:; symbols: MiniMaxM3MsaSparseAttentionMetadata, _create_msa_buffers, _build_msa_fields
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -23,23 +23,37 @@
+from unittest.mock import Mock
+from torch._dynamo.backends.common import aot_autograd
+from torch._functorch.aot_autograd import make_boxed_func
+from torch._higher_order_ops.auto_functionalize import auto_functionalized, auto_functionalized_v2
+from torch._subclasses.fake_tensor import FakeTensorMode
+from torch.fx.experimental.symbolic_shapes import ShapeEnv
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -838,6 +838,54 @@ def _minimax_m3_qkv_index_proj_fake(
+# Projection and cache insertion inspect runtime shapes and layouts. Keep those
+# checks opaque to avoid Dynamo specialization or graph breaks while PCG captures
+# the fused kernels; explicit mutable cache inputs keep their writes visible.
+@torch.library.custom_op(
+    "trtllm::minimax_m3_fused_sparse_qkv_producer",
+    mutates_args=("kv_cache", "index_k_cache"),
diff -- tests/unittest/_torch/multi_gpu/test_minimax_m3_piecewise.py
@@ -0,0 +1,196 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +367/-32; `tests/unittest/_torch/multi_gpu/test_minimax_m3_piecewise.py` added +196/-0; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +88/-5
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +114/-24; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +17/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/test-db/l0_cpu.yml`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`, `tests/unittest/_torch/attention/kernels/parallel_hw_agnostic/test_fused_qk_norm_rope.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19422 - [None][perf] Add MiniMax-M3 NVFP4 KV cache support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19422
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/triton_sparse_decode.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` and 13 files; associated commits `fba7b54e6bdc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 45 files, +8799/-317, 6930 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +247/-7 (254 lines); hunks: -23,7 +23,7; -38,11 +38,15; symbols: test_nvfp4_cache_fused_layout_validation, test_nvfp4_reload_preserves_attention_scale_storage, load_scales, read_scales, touching `test_nvfp4_cache_fused_layout_validation, test_nvfp4_reload_preserves_attention_scale_storage, load_scales`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +170/-26 (196 lines); hunks: -31,11 +31,14; -228,6 +231,14 @@ def load_five_way_weights(self, shards: Dict[str, Dict]) ->...; symbols: load_five_way_weights, get_text_model_config, _nvfp4_cache_supports_fused_write, _validate_sparse_attention_runtime_config, touching `load_five_way_weights, get_text_model_config, _nvfp4_cache_supports_fused_write`; `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` modified +3/-0 (3 lines); hunks: -184,6 +184,9 @@ def test_load_weights_accepts_base_mapper_without_params_map...; symbols: test_load_weights_accepts_base_mapper_without_params_map, touching `test_load_weights_accepts_base_mapper_without_params_map`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/triton_sparse_decode.py` modified +947/-85 (1032 lines); hunks: -11,15 +11,24; -50,11 +59,62; symbols: _pdl_enabled, _e2m1x2_to_f16x2, _dequant_nvfp4_rows, _gqa_sparse_decode_kernel, touching `_pdl_enabled, _e2m1x2_to_f16x2, _dequant_nvfp4_rows`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +247/-7 (254 lines); hunks: -23,7 +23,7; -38,11 +38,15; symbols: test_nvfp4_cache_fused_layout_validation, test_nvfp4_reload_preserves_attention_scale_storage, load_scales, read_scales
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +170/-26 (196 lines); hunks: -31,11 +31,14; -228,6 +231,14 @@ def load_five_way_weights(self, shards: Dict[str, Dict]) ->...; symbols: load_five_way_weights, get_text_model_config, _nvfp4_cache_supports_fused_write, _validate_sparse_attention_runtime_config
  - `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` modified +3/-0 (3 lines); hunks: -184,6 +184,9 @@ def test_load_weights_accepts_base_mapper_without_params_map...; symbols: test_load_weights_accepts_base_mapper_without_params_map
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/triton_sparse_decode.py` modified +947/-85 (1032 lines); hunks: -11,15 +11,24; -50,11 +59,62; symbols: _pdl_enabled, _e2m1x2_to_f16x2, _dequant_nvfp4_rows, _gqa_sparse_decode_kernel
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` modified +632/-3 (635 lines); hunks: -10,19 +10,32; -32,7 +45,7; symbols: _make_inputs, _dequant_nvfp4_flat, _make_nvfp4_inputs, _run_nvfp4
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -23,7 +23,7 @@
-from unittest.mock import Mock
+from unittest.mock import Mock, create_autospec
@@ -38,11 +38,15 @@
+from tensorrt_llm._torch.attention.backends.fmha.msa_prefill import _aligned_nvfp4_dequant_scales
+from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
+    MiniMaxM3KVCacheManagerV2,
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -31,11 +31,14 @@
+from tensorrt_llm.logger import logger
+from tensorrt_llm.quantization.mode import QuantAlgo
+from ..attention.backends.fmha.msa_prefill import _aligned_nvfp4_dequant_scales
@@ -228,6 +231,14 @@ def load_five_way_weights(self, shards: Dict[str, Dict]) -> None:
+        # KV calibration is per tensor, independent of the TP row partition.
+        for key in ("k_scale", "v_scale"):
diff -- tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py
@@ -184,6 +184,9 @@ def test_load_weights_accepts_base_mapper_without_params_map() -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +247/-7; `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` modified +3/-0; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` modified +632/-3; `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_nvfp4_horizontal_producer.py` added +438/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +170/-26; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/triton_sparse_decode.py` modified +947/-85; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +563/-4; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py` modified +372/-4
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/gsm8k_inferencex.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19113 - [None][fix] Guard MiniMax-M3 FP8 indexer against padded -1 cache slots

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19113
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_utils.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/paged_cache.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/triton_sparse_decode.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` and 9 files; associated commits `7950afe4013b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +377/-21, 646 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +60/-0 (60 lines); hunks: -70,6 +70,7; -598,6 +599,7 @@ def _dispatch_attention_backend(self, q, k, v, idx_q, idx_k,...; symbols: _dispatch_attention_backend, _has_cuda, test_attention_dispatch_clips_the_piecewise_token_pad, capture, touching `_dispatch_attention_backend, _has_cuda, test_attention_dispatch_clips_the_piecewise_token_pad`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +40/-10 (50 lines); hunks: -952,6 +952,40 @@ def _minimax_m3_fused_sparse_qkv_producer_fake(; -989,15 +1023,9 @@ def minimax_m3_attn_custom_op_inplace(; symbols: _minimax_m3_fused_sparse_qkv_producer_fake, _dispatch_attention_over_live_tokens, minimax_m3_attn_custom_op_inplace, _forward_attention_core, touching `_minimax_m3_fused_sparse_qkv_producer_fake, _dispatch_attention_over_live_tokens, minimax_m3_attn_custom_op_inplace`; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +103/-0 (103 lines); hunks: -76,6 +76,9 @@ def test_msa_metadata_clears_padded_cache_slot_tail(; -685,6 +688,8 @@ def get_index_k_buffer(self, layer_idx):; symbols: test_msa_metadata_clears_padded_cache_slot_tail, get_index_k_buffer, msa_write_idx_k, test_the_decode_span_of_a_mixed_step_is_its_generation_suffix, touching `test_msa_metadata_clears_padded_cache_slot_tail, get_index_k_buffer, msa_write_idx_k`; `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_indexer.py` modified +80/-0 (80 lines); hunks: -78,6 +78,37 @@ def _strided_cache(num_pages: int, page_size: int = 128, stri...; -163,6 +194,55 @@ def test_minimax_m3_fp8_indexer_defensively_skips_invalid_d...; symbols: _strided_cache, _guarded_cache, _assert_all_zero, _run, touching `_strided_cache, _guarded_cache, _assert_all_zero`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +60/-0 (60 lines); hunks: -70,6 +70,7; -598,6 +599,7 @@ def _dispatch_attention_backend(self, q, k, v, idx_q, idx_k,...; symbols: _dispatch_attention_backend, _has_cuda, test_attention_dispatch_clips_the_piecewise_token_pad, capture
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +40/-10 (50 lines); hunks: -952,6 +952,40 @@ def _minimax_m3_fused_sparse_qkv_producer_fake(; -989,15 +1023,9 @@ def minimax_m3_attn_custom_op_inplace(; symbols: _minimax_m3_fused_sparse_qkv_producer_fake, _dispatch_attention_over_live_tokens, minimax_m3_attn_custom_op_inplace, _forward_attention_core
  - `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +103/-0 (103 lines); hunks: -76,6 +76,9 @@ def test_msa_metadata_clears_padded_cache_slot_tail(; -685,6 +688,8 @@ def get_index_k_buffer(self, layer_idx):; symbols: test_msa_metadata_clears_padded_cache_slot_tail, get_index_k_buffer, msa_write_idx_k, test_the_decode_span_of_a_mixed_step_is_its_generation_suffix
  - `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_indexer.py` modified +80/-0 (80 lines); hunks: -78,6 +78,37 @@ def _strided_cache(num_pages: int, page_size: int = 128, stri...; -163,6 +194,55 @@ def test_minimax_m3_fp8_indexer_defensively_skips_invalid_d...; symbols: _strided_cache, _guarded_cache, _assert_all_zero, _run
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_utils.py` modified +29/-2 (31 lines); hunks: -23,6 +23,21; -103,6 +118,7 @@ def write_msa_main_kv(; symbols: check_decode_span_shape, is_msa_layer, write_msa_main_kv, write_msa_phase_kv
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -70,6 +70,7 @@
+    _dispatch_attention_over_live_tokens,
@@ -598,6 +599,7 @@ def _dispatch_attention_backend(self, q, k, v, idx_q, idx_k, attn_metadata, outp
+    # The dispatch clips to the live tokens and leaves the pad rows as they came.
@@ -1141,6 +1143,64 @@ def _has_cuda() -> bool:
+def test_attention_dispatch_clips_the_piecewise_token_pad():
+    """Only the live tokens reach the attention core, and the output's pad rows
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -952,6 +952,40 @@ def _minimax_m3_fused_sparse_qkv_producer_fake(
+def _dispatch_attention_over_live_tokens(
+    attn_layer: "MiniMaxM3Attention",
+    q: torch.Tensor,
+    k: Optional[torch.Tensor],
+    v: Optional[torch.Tensor],
+    idx_q: Optional[torch.Tensor],
diff -- tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py
@@ -76,6 +76,9 @@ def test_msa_metadata_clears_padded_cache_slot_tail(
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +60/-0; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +103/-0; `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_indexer.py` modified +80/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +40/-10; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_utils.py` modified +29/-2; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +23/-2; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/paged_cache.py` modified +21/-0; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` modified +11/-0
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py`, `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/thop/parallel_hw_agnostic/test_minimax_m3_fp8_indexer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19768 - [None][perf] reuse MiniMax-M3 NVFP4 query-length buffer

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19768
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`; associated commits `d27e97f6dece`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +11/-1, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +11/-1 (12 lines); hunks: -165,6 +165,7 @@ class MiniMaxM3MsaSparseAttentionMetadata(TrtllmAttentionMet...; -451,6 +452,13 @@ def _create_msa_buffers(self) -> None:; symbols: MiniMaxM3MsaSparseAttentionMetadata, _create_msa_buffers, _build_msa_fields, touching `MiniMaxM3MsaSparseAttentionMetadata, _create_msa_buffers, _build_msa_fields`.
- Code diff details:
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +11/-1 (12 lines); hunks: -165,6 +165,7 @@ class MiniMaxM3MsaSparseAttentionMetadata(TrtllmAttentionMet...; -451,6 +452,13 @@ def _create_msa_buffers(self) -> None:; symbols: MiniMaxM3MsaSparseAttentionMetadata, _create_msa_buffers, _build_msa_fields
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py
@@ -165,6 +165,7 @@ class MiniMaxM3MsaSparseAttentionMetadata(TrtllmAttentionMetadata):
+    msa_qo_lens_cuda: Optional[torch.Tensor] = None
@@ -451,6 +452,13 @@ def _create_msa_buffers(self) -> None:
+            self.msa_qo_lens_cuda = self.get_empty(
+                buffers,
+                (max_num_sequences,),
+                cache_name="msa_qo_lens_cuda",
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +11/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19731 - [None][perf] MiniMax-M3: native P128 draft KV view for the NVFP4 hybrid cache

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19731
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`; associated commits `e0d1e933c75d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +189/-593, 1102 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +1/-1 (2 lines); hunks: -2884,7 +2884,7 @@ def __init__(self, model_config: "ModelConfig[PretrainedCo...; symbols: __init__, touching `__init__`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +93/-328 (421 lines); hunks: -22,13 +22,14; -268,12 +269,6 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):; symbols: MiniMaxM3KVCacheManagerV2, __init__, _build_cache_config, get_layer_bytes_per_token, touching `MiniMaxM3KVCacheManagerV2, __init__, _build_cache_config`; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +78/-124 (202 lines); hunks: -31,12 +31,15; -56,7 +59,9; symbols: test_nvfp4_shared_draft_constructs_and_converts_heterogeneous_page_tables, touching `test_nvfp4_shared_draft_constructs_and_converts_heterogeneous_page_tables`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py` modified +0/-112 (112 lines); hunks: -71,61 +71,6 @@ def _fused_paged_scatter_kernel(; -330,62 +275,6 @@ def fused_write_layer_caches(; symbols: _fused_paged_scatter_kernel, _fused_subpaged_scatter_kernel, _fused_nvfp4_paged_scatter_kernel, fused_write_layer_caches, touching `_fused_paged_scatter_kernel, _fused_subpaged_scatter_kernel, _fused_nvfp4_paged_scatter_kernel`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +1/-1 (2 lines); hunks: -2884,7 +2884,7 @@ def __init__(self, model_config: "ModelConfig[PretrainedCo...; symbols: __init__
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +93/-328 (421 lines); hunks: -22,13 +22,14; -268,12 +269,6 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):; symbols: MiniMaxM3KVCacheManagerV2, __init__, _build_cache_config, get_layer_bytes_per_token
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +78/-124 (202 lines); hunks: -31,12 +31,15; -56,7 +59,9; symbols: test_nvfp4_shared_draft_constructs_and_converts_heterogeneous_page_tables
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py` modified +0/-112 (112 lines); hunks: -71,61 +71,6 @@ def _fused_paged_scatter_kernel(; -330,62 +275,6 @@ def fused_write_layer_caches(; symbols: _fused_paged_scatter_kernel, _fused_subpaged_scatter_kernel, _fused_nvfp4_paged_scatter_kernel, fused_write_layer_caches
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` modified +4/-2 (6 lines); hunks: -219,11 +219,13 @@ def uniform_subpages_per_slot(kv_cache_manager) -> int:; symbols: uniform_subpages_per_slot
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -2884,7 +2884,7 @@ def __init__(self, model_config: "ModelConfig[PretrainedConfig]"):
-            # one-model Eagle layer has no shipped P32 NVFP4 decode cubin.
+            # one-model Eagle layer has no shipped NVFP4 trtllm-gen cubin.
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py
@@ -22,13 +22,14 @@
+  * :class:`MiniMaxM3DraftKVCacheView` — FP8/P128 view of the shared Eagle3
+    draft layer when the target KV cache is NVFP4.
-import numpy as np
@@ -268,12 +269,6 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):
-    # In the hybrid NVFP4/FP8 cache, shared FP8 Eagle layers require physical
-    # P32 pages for SM100/SM103 kernel compatibility. The KVCM config describes
diff -- tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py
@@ -31,12 +31,15 @@
-    MiniMaxM3DraftSubpageView,
+    MiniMaxM3DraftKVCacheView,
+from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.trtllm_gen_dense_decode import (
+    uniform_subpages_per_slot,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +1/-1; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +93/-328; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/msa_scatter.py` modified +0/-112; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` modified +4/-2
  - tests: `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +78/-124
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19613 - [None][perf] Allow prefix-tokenization cache for MiniMax-M3 text-only prompts

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19613
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`; associated commits `6603d00dc2db`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +46/-1, 105 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +16/-0 (16 lines); hunks: -1737,15 +1737,19 @@ class MiniMaxM3VLInputProcessor:; -1770,6 +1774,15 @@ def __init__(; symbols: MiniMaxM3VLInputProcessor, __init__, call_with_text_prompt, touching `MiniMaxM3VLInputProcessor, __init__, call_with_text_prompt`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +16/-0 (16 lines); hunks: -1737,15 +1737,19 @@ class MiniMaxM3VLInputProcessor:; -1770,6 +1774,15 @@ def __init__(; symbols: MiniMaxM3VLInputProcessor, __init__, call_with_text_prompt
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py
@@ -1737,15 +1737,19 @@ class MiniMaxM3VLInputProcessor:
+    supports_tokenization_cache = True
+        enable_tokenization_cache: bool = False,
+        from tensorrt_llm.logger import logger
@@ -1770,6 +1774,15 @@ def __init__(
+        # The HF processor tokenizes with add_special_tokens=True and the cache with False,
+        # so their ids match only if the tokenizer adds no special tokens.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +16/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19657 - [TRTLLM-16670][feat] Add MiniMax H3 ref2va mode support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19657
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/minimax-h3-ref2va-bf16-1gpu.yaml`, `examples/visual_gen/models/minimax_h3.py`; associated commits `aa026bf86db4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +1135/-76, 1585 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` modified +154/-60 (214 lines); hunks: -15,7 +15,7; -28,9 +28,15; symbols: _check_denoise_step, MiniMaxH3Pipeline, __init__, default_generation_params, touching `_check_denoise_step, MiniMaxH3Pipeline, __init__`; `examples/visual_gen/models/minimax_h3.py` modified +42/-1 (43 lines); hunks: -23,6 +23,7; -41,6 +42,34 @@ def main() -> None:; symbols: main, touching `main`; `examples/visual_gen/configs/minimax-h3-ref2va-bf16-1gpu.yaml` added +14/-0 (14 lines); hunks: -0,0 +1,14.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` modified +154/-60 (214 lines); hunks: -15,7 +15,7; -28,9 +28,15; symbols: _check_denoise_step, MiniMaxH3Pipeline, __init__, default_generation_params
  - `examples/visual_gen/models/minimax_h3.py` modified +42/-1 (43 lines); hunks: -23,6 +23,7; -41,6 +42,34 @@ def main() -> None:; symbols: main
  - `examples/visual_gen/configs/minimax-h3-ref2va-bf16-1gpu.yaml` added +14/-0 (14 lines); hunks: -0,0 +1,14
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py
@@ -15,7 +15,7 @@
-"""TRT-LLM VisualGen pipeline for MiniMax-H3 FL2VA checkpoints."""
+"""TRT-LLM VisualGen pipeline for MiniMax-H3 FL2VA and Ref2VA checkpoints."""
@@ -28,9 +28,15 @@
+from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
-from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, RefSlotSpec, RoleSpec
+from tensorrt_llm._torch.visual_gen.pipeline import (
diff -- examples/visual_gen/models/minimax_h3.py
@@ -23,6 +23,7 @@
+from tensorrt_llm.visual_gen.params import MediaRef
@@ -41,6 +42,34 @@ def main() -> None:
+    parser.add_argument(
+        "--image",
+        action="append",
+        default=[],
diff -- examples/visual_gen/configs/minimax-h3-ref2va-bf16-1gpu.yaml
@@ -0,0 +1,14 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` modified +154/-60
  - docs: `examples/visual_gen/models/minimax_h3.py` modified +42/-1; `examples/visual_gen/configs/minimax-h3-ref2va-bf16-1gpu.yaml` added +14/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20076 - [None][test] Update MiniMax M3 EAGLE3 draft model directory

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20076
- Status/date: merged / 2026-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/vr200_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml` and 8 files; associated commits `cf71337fbed9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +8/-8, 72 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -136,7 +136,7 @@ worker_config:; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -135,7 +135,7 @@ worker_config:; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -135,7 +135,7 @@ worker_config:; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -137,7 +137,7 @@ worker_config:.
- Code diff details:
  - `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -136,7 +136,7 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -135,7 +135,7 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -135,7 +135,7 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -137,7 +137,7 @@ worker_config:
  - `tests/scripts/perf/disaggregated/vr200_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -144,7 +144,7 @@ worker_config:
- Key code excerpts:

```diff
diff -- tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml
@@ -136,7 +136,7 @@ worker_config:
-      speculative_model: inferact_minimax-m3-eagle3-gqa/hf/hf-9669248_orig
+      speculative_model: MiniMax-M3-EAGLE3-GQA
diff -- tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml
@@ -135,7 +135,7 @@ worker_config:
-      speculative_model: inferact_minimax-m3-eagle3-gqa/hf/hf-9669248_orig
+      speculative_model: MiniMax-M3-EAGLE3-GQA
diff -- tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml
@@ -135,7 +135,7 @@ worker_config:
-      speculative_model: inferact_minimax-m3-eagle3-gqa/hf/hf-9669248_orig
+      speculative_model: MiniMax-M3-EAGLE3-GQA
diff -- tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml
@@ -137,7 +137,7 @@ worker_config:
-      speculative_model: inferact_minimax-m3-eagle3-gqa/hf/hf-9669248_orig
+      speculative_model: MiniMax-M3-EAGLE3-GQA
diff -- tests/scripts/perf/disaggregated/vr200_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml
@@ -144,7 +144,7 @@ worker_config:
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1; `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1; `tests/scripts/perf/disaggregated/vr200_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1; `tests/scripts/perf/disaggregated/vr200_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep16_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con256_ctx4_tp4_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tep2_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_minimax-m3-fp4_8k1k_con30_ctx1_tp4_gen2_tp4_eplb0_eagle3_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19974 - [None][perf] MiniMax-M3: remove the host overhead that made NVFP4 KV slower than FP8

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19974
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/triton_sparse_decode.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` and 6 files; associated commits `d68ea55c1213`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +225/-110, 837 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +63/-42 (105 lines); hunks: -698,7 +698,7 @@ def test_piecewise_captured_producer_preserves_symbolic_shapes(; -707,8 +707,9 @@ def test_piecewise_captured_producer_preserves_symbolic_shapes(; symbols: test_piecewise_captured_producer_preserves_symbolic_shapes, test_piecewise_captures_horizontal_producer_before_attention, touching `test_piecewise_captured_producer_preserves_symbolic_shapes, test_piecewise_captures_horizontal_producer_before_attention`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +23/-22 (45 lines); hunks: -909,27 +909,28 @@ def _minimax_m3_qkv_index_proj_fake(; -939,6 +940,7 @@ def _minimax_m3_fused_sparse_qkv_producer_fake(; symbols: _minimax_m3_qkv_index_proj_fake, minimax_m3_fused_sparse_qkv_producer, _minimax_m3_fused_sparse_qkv_producer_fake, _fused_fp8_qkv_indexer_norm_rope_kv_insert, touching `_minimax_m3_qkv_index_proj_fake, minimax_m3_fused_sparse_qkv_producer, _minimax_m3_fused_sparse_qkv_producer_fake`; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +51/-2 (53 lines); hunks: -226,6 +226,7 @@ def fake_get_index_k_buffer(self, layer_idx, **kwargs):; -307,6 +308,7 @@ def resolve_index_view(; symbols: fake_get_index_k_buffer, resolve_index_view, test_msa_buffers_include_graph_stable_block_table, test_msa_buffers_stage_local_cache_views, touching `fake_get_index_k_buffer, resolve_index_view, test_msa_buffers_include_graph_stable_block_table`; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +22/-20 (42 lines); hunks: -62,7 +62,7; -95,23 +95,8 @@ def test_nvfp4_shared_draft_constructs_and_converts_heterogen...; symbols: test_nvfp4_shared_draft_constructs_and_converts_heterogeneous_page_tables, test_virtual_pool_is_rooted_at_the_draft_k_page, test_block_offset_copy_fills_the_virtual_pool_from_the_source_pool, touching `test_nvfp4_shared_draft_constructs_and_converts_heterogeneous_page_tables, test_virtual_pool_is_rooted_at_the_draft_k_page, test_block_offset_copy_fills_the_virtual_pool_from_the_source_pool`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +63/-42 (105 lines); hunks: -698,7 +698,7 @@ def test_piecewise_captured_producer_preserves_symbolic_shapes(; -707,8 +707,9 @@ def test_piecewise_captured_producer_preserves_symbolic_shapes(; symbols: test_piecewise_captured_producer_preserves_symbolic_shapes, test_piecewise_captures_horizontal_producer_before_attention
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +23/-22 (45 lines); hunks: -909,27 +909,28 @@ def _minimax_m3_qkv_index_proj_fake(; -939,6 +940,7 @@ def _minimax_m3_fused_sparse_qkv_producer_fake(; symbols: _minimax_m3_qkv_index_proj_fake, minimax_m3_fused_sparse_qkv_producer, _minimax_m3_fused_sparse_qkv_producer_fake, _fused_fp8_qkv_indexer_norm_rope_kv_insert
  - `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +51/-2 (53 lines); hunks: -226,6 +226,7 @@ def fake_get_index_k_buffer(self, layer_idx, **kwargs):; -307,6 +308,7 @@ def resolve_index_view(; symbols: fake_get_index_k_buffer, resolve_index_view, test_msa_buffers_include_graph_stable_block_table, test_msa_buffers_stage_local_cache_views
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +22/-20 (42 lines); hunks: -62,7 +62,7; -95,23 +95,8 @@ def test_nvfp4_shared_draft_constructs_and_converts_heterogen...; symbols: test_nvfp4_shared_draft_constructs_and_converts_heterogeneous_page_tables, test_virtual_pool_is_rooted_at_the_draft_k_page, test_block_offset_copy_fills_the_virtual_pool_from_the_source_pool
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +28/-0 (28 lines); hunks: -326,6 +326,9 @@ def __init__(; -379,6 +382,13 @@ def __init__(; symbols: __init__, _validate_speculative_config, _prepare_page_table_tensor
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -698,7 +698,7 @@ def test_piecewise_captured_producer_preserves_symbolic_shapes(
-            hidden, positions, kv_cache, index_cache, slots, "3"
+            hidden, positions, kv_cache, index_cache, None, slots, "3"
@@ -707,8 +707,9 @@ def test_piecewise_captured_producer_preserves_symbolic_shapes(
+@pytest.mark.parametrize("kv_dtype", ["fp8", "nvfp4"])
-    monkeypatch: pytest.MonkeyPatch,
+    monkeypatch: pytest.MonkeyPatch, kv_dtype: str
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -909,27 +909,28 @@ def _minimax_m3_qkv_index_proj_fake(
-    mutates_args=("kv_cache", "index_k_cache"),
+    mutates_args=("kv_cache", "index_k_cache", "kv_scale_cache"),
+    kv_scale_cache: Optional[torch.Tensor],
-    """Capture projection, norm, RoPE and FP8 cache insertion together."""
+    """Capture projection, norm, RoPE and FP8/NVFP4 cache insertion together."""
-        cache_tensors=(kv_cache, index_k_cache, out_cache_loc),
diff -- tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py
@@ -226,6 +226,7 @@ def fake_get_index_k_buffer(self, layer_idx, **kwargs):
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +63/-42; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +51/-2; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +22/-20
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +23/-22; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +28/-0; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/triton_sparse_decode.py` modified +10/-15; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +10/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20159 - [TRTLLM-16992][perf] Use paged attention for MiniMax-M3 dense layers

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20159
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`, `tests/unittest/_torch/models/test_minimax_m3.py` and 6 files; associated commits `4271011718a3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +452/-106, 973 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +145/-0 (145 lines); hunks: -2712,3 +2712,148 @@ def test_minimax_m3_swiglu_oai_fused_matches_reference(d...; symbols: test_minimax_m3_swiglu_oai_fused_matches_reference, test_minimax_m3_dense_backend_library_order, check_forward, touching `test_minimax_m3_swiglu_oai_fused_matches_reference, test_minimax_m3_dense_backend_library_order, check_forward`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +70/-59 (129 lines); hunks: -30,6 +30,7; -38,7 +39,10; symbols: __init__, _init_native_dense_attention, apply_qk_norm, _dense_forward, touching `__init__, _init_native_dense_attention, apply_qk_norm`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +60/-27 (87 lines); hunks: -247,21 +247,22 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):; -288,7 +289,10 @@ def __init__(; symbols: MiniMaxM3KVCacheManagerV2, __init__, add_dummy_requests, touching `MiniMaxM3KVCacheManagerV2, __init__, add_dummy_requests`; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +78/-4 (82 lines); hunks: -12,9 +12,9; -207,7 +207,7 @@ def test_virtual_pool_is_rooted_at_the_draft_k_page():; symbols: test_virtual_pool_is_rooted_at_the_draft_k_page, test_block_offset_copy_fills_the_virtual_pool_from_the_source_pool, fake_device_copy, CacheSetupReached, touching `test_virtual_pool_is_rooted_at_the_draft_k_page, test_block_offset_copy_fills_the_virtual_pool_from_the_source_pool, fake_device_copy`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +145/-0 (145 lines); hunks: -2712,3 +2712,148 @@ def test_minimax_m3_swiglu_oai_fused_matches_reference(d...; symbols: test_minimax_m3_swiglu_oai_fused_matches_reference, test_minimax_m3_dense_backend_library_order, check_forward
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +70/-59 (129 lines); hunks: -30,6 +30,7; -38,7 +39,10; symbols: __init__, _init_native_dense_attention, apply_qk_norm, _dense_forward
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +60/-27 (87 lines); hunks: -247,21 +247,22 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):; -288,7 +289,10 @@ def __init__(; symbols: MiniMaxM3KVCacheManagerV2, __init__, add_dummy_requests
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +78/-4 (82 lines); hunks: -12,9 +12,9; -207,7 +207,7 @@ def test_virtual_pool_is_rooted_at_the_draft_k_page():; symbols: test_virtual_pool_is_rooted_at_the_draft_k_page, test_block_offset_copy_fills_the_virtual_pool_from_the_source_pool, fake_device_copy, CacheSetupReached
  - `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` modified +39/-10 (49 lines); hunks: -95,13 +95,19 @@ def test_v2_disagg_role_mapper_kind_defaults() -> None:; -114,6 +120,7 @@ def fake_base_init(self: KVCacheManagerV2, *args: Any, **kwa...; symbols: test_v2_disagg_role_mapper_kind_defaults, test_minimax_disagg_role_mapper_kinds, fake_base_init
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -2712,3 +2712,148 @@ def test_minimax_m3_swiglu_oai_fused_matches_reference(dtype):
+@pytest.mark.cpu_only
+@pytest.mark.parametrize(
+    "libraries,available,use_native",
+    [
+        ("flashinfer_trtllm_gen,fallback", True, True),
+        ("fallback,flashinfer_trtllm_gen", True, False),
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -30,6 +30,7 @@
+from tensorrt_llm.bindings import DataType
@@ -38,7 +39,10 @@
+from ..attention.backends.fmha.fallback import FallbackFmha
+from ..attention.backends.fmha.flashinfer_trtllm_gen import FlashInferTrtllmGenFmha
+from ..attention.backends.fmha.registry import get_enabled_fmha_lib_classes
@@ -52,6 +56,7 @@
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py
@@ -247,21 +247,22 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +145/-0; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +78/-4; `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` modified +39/-10
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +70/-59; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +60/-27
  - docs: `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +2/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`, `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20163 - [None][test] Kimi-K3 and MiniMax-M3 AgentX perf-sanity cases, AgentX single-phase lanes, drop gpt-oss

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20163
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_minimax_m3_fp4_agentx_grace_blackwell.yaml`; associated commits `3163e66b2c5b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +1792/-127, 2450 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/gb300_minimax_m3_fp4_agentx_grace_blackwell.yaml` added +222/-0 (222 lines); hunks: -0,0 +1,222.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/gb300_minimax_m3_fp4_agentx_grace_blackwell.yaml` added +222/-0 (222 lines); hunks: -0,0 +1,222
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_minimax_m3_fp4_agentx_grace_blackwell.yaml
@@ -0,0 +1,222 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# MiniMax-M3 NVFP4 + EAGLE3-GQA, AgentX agentic trace replay, aggregated (GB300).
+# Ported from the InferenceX AgentX GB300 "agg" recipe (gb300.yaml; its dynamo frontend replaced by trtllm-serve). Three of its
+# points, one server each:
+#   tp4 con1  mtp7   low-latency end
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_minimax_m3_fp4_agentx_grace_blackwell.yaml` added +222/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/aggregated/gb300_minimax_m3_fp4_agentx_grace_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20699 - [None][perf] MiniMax-M3: BF16-split tensor-core router GEMM

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20699
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/test_minimax_m3.py`; associated commits `522daa8cdf41`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +209/-2, 255 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +144/-0 (144 lines); hunks: -2460,6 +2460,150 @@ def test_minimax_m3_fused_routing_cuda_graph_replay_trac...; symbols: test_minimax_m3_fused_routing_cuda_graph_replay_tracks_inputs, test_minimax_m3_gate_stays_fp32_when_tf32_is_allowed, _router_topk_mismatches, test_minimax_m3_split_router_weight_reconstructs_fp32, touching `test_minimax_m3_fused_routing_cuda_graph_replay_tracks_inputs, test_minimax_m3_gate_stays_fp32_when_tf32_is_allowed, _router_topk_mismatches`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +62/-2 (64 lines); hunks: -555,6 +555,35 @@ def _build_swiglu_oai_dense_mlp(; -586,10 +615,35 @@ def __init__(; symbols: _build_swiglu_oai_dense_mlp, split_router_weight_bf16, MiniMaxM3Gate, __init__, touching `_build_swiglu_oai_dense_mlp, split_router_weight_bf16, MiniMaxM3Gate`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +144/-0 (144 lines); hunks: -2460,6 +2460,150 @@ def test_minimax_m3_fused_routing_cuda_graph_replay_trac...; symbols: test_minimax_m3_fused_routing_cuda_graph_replay_tracks_inputs, test_minimax_m3_gate_stays_fp32_when_tf32_is_allowed, _router_topk_mismatches, test_minimax_m3_split_router_weight_reconstructs_fp32
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +62/-2 (64 lines); hunks: -555,6 +555,35 @@ def _build_swiglu_oai_dense_mlp(; -586,10 +615,35 @@ def __init__(; symbols: _build_swiglu_oai_dense_mlp, split_router_weight_bf16, MiniMaxM3Gate, __init__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -2460,6 +2460,150 @@ def test_minimax_m3_fused_routing_cuda_graph_replay_tracks_inputs() -> None:
+@pytest.mark.gpu
+@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 router gate needs CUDA")
+@pytest.mark.parametrize("num_tokens", [1, 64, 2048])
+def test_minimax_m3_gate_stays_fp32_when_tf32_is_allowed(num_tokens: int) -> None:
+    """The router GEMM is FP32 (as in SGLang) even when torch runs fp32 matmuls as TF32."""
+    hidden_size, num_experts = 6144, 128
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -555,6 +555,35 @@ def _build_swiglu_oai_dense_mlp(
+ROUTER_BF16_SPLIT_TERMS = 3
+"""int: BF16 terms the FP32 router weight is split into for the tensor-core router GEMM."""
+def split_router_weight_bf16(
+    weight: torch.Tensor, terms: int = ROUTER_BF16_SPLIT_TERMS
+) -> torch.Tensor:
+    """Split the FP32 router weight into BF16 terms laid side by side along K.
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +144/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +62/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19975 - [None][perf] MiniMax-M3: parallelize MSA indexer scoring over cached prefix dimension

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19975
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py`, `tests/unittest/_torch/models/test_minimax_m3.py`; associated commits `0c9b463e3411`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +312/-13, 458 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +1/-1 (2 lines); hunks: -985,7 +985,7 @@ def test_piecewise_attention_boundary_preserves_indexer_cach...; symbols: test_piecewise_attention_boundary_preserves_indexer_cache_contract, touching `test_piecewise_attention_boundary_preserves_indexer_cache_contract`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py` modified +153/-1 (154 lines); hunks: -14,11 +14,16; -155,6 +160,148 @@ def _proxy_max_score(; symbols: _proxy_max_score, _proxy_kv_splits, _segmented_proxy_plan, segmented_proxy_plan, touching `_proxy_max_score, _proxy_kv_splits, _segmented_proxy_plan`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +28/-7 (35 lines); hunks: -60,7 +60,7; -194,6 +194,7 @@ class MiniMaxM3MsaSparseAttentionMetadata(TrtllmAttentionMet...; symbols: _cache_device, MiniMaxM3MsaSparseAttentionMetadata, msa_prefill_proxy_plan, msa_prefill_proxy_kv_indices, touching `_cache_device, MiniMaxM3MsaSparseAttentionMetadata, msa_prefill_proxy_plan`; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +3/-2 (5 lines); hunks: -804,7 +804,7 @@ class FakeMetadata:; -923,7 +923,7 @@ class FakeMetadata:; symbols: FakeMetadata, msa_proxy_max_score_view, touching `FakeMetadata, msa_proxy_max_score_view`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +1/-1 (2 lines); hunks: -985,7 +985,7 @@ def test_piecewise_attention_boundary_preserves_indexer_cach...; symbols: test_piecewise_attention_boundary_preserves_indexer_cache_contract
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py` modified +153/-1 (154 lines); hunks: -14,11 +14,16; -155,6 +160,148 @@ def _proxy_max_score(; symbols: _proxy_max_score, _proxy_kv_splits, _segmented_proxy_plan, segmented_proxy_plan
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +28/-7 (35 lines); hunks: -60,7 +60,7; -194,6 +194,7 @@ class MiniMaxM3MsaSparseAttentionMetadata(TrtllmAttentionMet...; symbols: _cache_device, MiniMaxM3MsaSparseAttentionMetadata, msa_prefill_proxy_plan, msa_prefill_proxy_kv_indices
  - `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +3/-2 (5 lines); hunks: -804,7 +804,7 @@ class FakeMetadata:; -923,7 +923,7 @@ class FakeMetadata:; symbols: FakeMetadata, msa_proxy_max_score_view
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -985,7 +985,7 @@ def test_piecewise_attention_boundary_preserves_indexer_cache_contract(
-        msa_kv_indices=torch.tensor([0, 1], dtype=torch.int32),
+        msa_prefill_proxy_kv_indices=torch.tensor([0, 1], dtype=torch.int32),
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py
@@ -14,11 +14,16 @@
+from types import ModuleType
+from tensorrt_llm._torch.attention.backends.fmha.utils import get_multi_processor_count_for_device
+from tensorrt_llm._utils import async_tensor_h2d
+    MSA_REQUIRED_HEAD_DIM,
@@ -155,6 +160,148 @@ def _proxy_max_score(
+# Longest segment of a split proxy plan: fmha_sm100 splits KV only on its 128-query tile.
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py
@@ -60,7 +60,7 @@
-from .msa_indexer import MsaIndexer, cutedsl_score_runner
+from .msa_indexer import MsaIndexer, cutedsl_score_runner, segmented_proxy_plan
@@ -194,6 +194,7 @@ class MiniMaxM3MsaSparseAttentionMetadata(TrtllmAttentionMetadata):
+    _msa_prefill_proxy_kv_indices: Optional[torch.Tensor] = None
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +1/-1; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +3/-2
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_indexer.py` modified +153/-1; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +28/-7
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20167 - [None][feat] Enable MiniMax-M3 on Rubin (SM107): NVFP4 KV exemption and 128-token paged FMHA kernels

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20167
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/triton_sparse_decode.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_kv_pool_zero_init.py` and 8 files; associated commits `854ccee8a9f0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +869/-30, 1177 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +12/-7 (19 lines); hunks: -2863,15 +2863,19 @@ def test_minimax_m3_swiglu_oai_fused_matches_reference(d...; -2892,6 +2896,7 @@ def test_minimax_m3_dense_backend_library_order(monkeypatc...; symbols: test_minimax_m3_swiglu_oai_fused_matches_reference, test_minimax_m3_dense_backend_library_order, touching `test_minimax_m3_swiglu_oai_fused_matches_reference, test_minimax_m3_dense_backend_library_order`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +6/-0 (6 lines); hunks: -30,6 +30,7; -1299,6 +1300,11 @@ def _init_native_dense_attention(self, model_config: Mode...; symbols: _init_native_dense_attention, touching `_init_native_dense_attention`; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +125/-0 (125 lines); hunks: -54,6 +54,7; -301,6 +302,45 @@ def fake_base_prepare(self, index_mapper_capacity):; symbols: fake_base_prepare, test_separate_draft_manager_opts_into_p128, test_update_resources_refuses_tree_relocation, test_draft_kv_cache_view_accessor_respects_local_layers, touching `fake_base_prepare, test_separate_draft_manager_opts_into_p128, test_update_resources_refuses_tree_relocation`; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_kv_pool_zero_init.py` added +93/-0 (93 lines); hunks: -0,0 +1,93; symbols: _nonzero_bytes, test_every_pool_view_is_zero_after_construction, touching `_nonzero_bytes, test_every_pool_view_is_zero_after_construction`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +12/-7 (19 lines); hunks: -2863,15 +2863,19 @@ def test_minimax_m3_swiglu_oai_fused_matches_reference(d...; -2892,6 +2896,7 @@ def test_minimax_m3_dense_backend_library_order(monkeypatc...; symbols: test_minimax_m3_swiglu_oai_fused_matches_reference, test_minimax_m3_dense_backend_library_order
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +6/-0 (6 lines); hunks: -30,6 +30,7; -1299,6 +1300,11 @@ def _init_native_dense_attention(self, model_config: Mode...; symbols: _init_native_dense_attention
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +125/-0 (125 lines); hunks: -54,6 +54,7; -301,6 +302,45 @@ def fake_base_prepare(self, index_mapper_capacity):; symbols: fake_base_prepare, test_separate_draft_manager_opts_into_p128, test_update_resources_refuses_tree_relocation, test_draft_kv_cache_view_accessor_respects_local_layers
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_kv_pool_zero_init.py` added +93/-0 (93 lines); hunks: -0,0 +1,93; symbols: _nonzero_bytes, test_every_pool_view_is_zero_after_construction
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +53/-2 (55 lines); hunks: -38,6 +38,7; -227,6 +228,28 @@ def extend_attention_op_pools_for_shared_draft_layers(; symbols: extend_attention_op_pools_for_shared_draft_layers, _require_trtllm_gen_extra_page_route, MiniMaxM3KVCacheManagerV2, __init__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -2863,15 +2863,19 @@ def test_minimax_m3_swiglu_oai_fused_matches_reference(dtype):
-    "libraries,available,use_native",
+    "libraries,available,extra_pages_only,use_native",
-        ("flashinfer_trtllm_gen,fallback", True, True),
-        ("fallback,flashinfer_trtllm_gen", True, False),
-        ("fallback", True, False),
-        ("flashinfer_trtllm_gen,fallback", False, False),
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -30,6 +30,7 @@
+from tensorrt_llm._utils import get_sm_version
@@ -1299,6 +1300,11 @@ def _init_native_dense_attention(self, model_config: ModelConfig) -> None:
+        if get_sm_version() == 107:
+            # SM107 admits the library only for the KV manager's extra page sizes
+            # (the Eagle3 draft layers at 128-token pages). Dense layers keep SDPA
+            # there, as before SM107 was admitted.
diff -- tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py
@@ -54,6 +54,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +12/-7; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +125/-0; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_kv_pool_zero_init.py` added +93/-0; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` modified +5/-5
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +6/-0; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +53/-2; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/triton_sparse_decode.py` modified +3/-3
  - docs: `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_kv_pool_zero_init.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20626 - [https://nvbugs/6963167][fix] MiniMax-M3 VL: serve-rendered prompts, video token counts, speculative decoding and KV reuse on multimodal requests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20626
- Status/date: merged / 2026-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`, `tests/unittest/_torch/models/test_minimax_m3_vl.py`, `tests/unittest/_torch/models/test_minimax_m3_vl_spec_reuse.py`; associated commits `a0cee56d3a6e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +1602/-129, 2341 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +737/-23 (760 lines); hunks: -15,6 +15,9; -30,6 +33,8; symbols: _make_vision_config_dict, test_clip_vision_config_from_dict_uses_checkpoint_fields, test_clip_vision_config_from_dict_ignores_unknown_keys, touching `_make_vision_config_dict, test_clip_vision_config_from_dict_uses_checkpoint_fields, test_clip_vision_config_from_dict_ignores_unknown_keys`; `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +265/-60 (325 lines); hunks: -14,8 +14,9; -37,6 +38,10; symbols: MiniMaxM3VLInputProcessor, __init__, _resolve_token_id, touching `MiniMaxM3VLInputProcessor, __init__, _resolve_token_id`; `tests/unittest/_torch/models/test_minimax_m3_vl_spec_reuse.py` added +266/-0 (266 lines); hunks: -0,0 +1,266; symbols: _FakeVisionTower, __init__, forward, _pixel_values, touching `_FakeVisionTower, __init__, forward`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +39/-12 (51 lines); hunks: -3091,8 +3091,10 @@ def _build_minimax_m3_vl_input_processor_registration():; -3264,6 +3266,16 @@ def forward(; symbols: _build_minimax_m3_vl_input_processor_registration, forward, touching `_build_minimax_m3_vl_input_processor_registration, forward`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +737/-23 (760 lines); hunks: -15,6 +15,9; -30,6 +33,8; symbols: _make_vision_config_dict, test_clip_vision_config_from_dict_uses_checkpoint_fields, test_clip_vision_config_from_dict_ignores_unknown_keys
  - `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +265/-60 (325 lines); hunks: -14,8 +14,9; -37,6 +38,10; symbols: MiniMaxM3VLInputProcessor, __init__, _resolve_token_id
  - `tests/unittest/_torch/models/test_minimax_m3_vl_spec_reuse.py` added +266/-0 (266 lines); hunks: -0,0 +1,266; symbols: _FakeVisionTower, __init__, forward, _pixel_values
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +39/-12 (51 lines); hunks: -3091,8 +3091,10 @@ def _build_minimax_m3_vl_input_processor_registration():; -3264,6 +3266,16 @@ def forward(; symbols: _build_minimax_m3_vl_input_processor_registration, forward
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3_vl.py
@@ -15,6 +15,9 @@
+import asyncio
+import base64
+import io
@@ -30,6 +33,8 @@
+    MINIMAX_M3_VL_VISION_END_TOKEN,
+    MINIMAX_M3_VL_VISION_START_TOKEN,
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py
@@ -14,8 +14,9 @@
-from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
+from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
+import numpy as np
@@ -37,6 +38,10 @@
+# Per-item markers the chat template renders for ``{"type": "image"}`` /
+# ``{"type": "video"}`` content entries; the HF processor expands each one.
diff -- tests/unittest/_torch/models/test_minimax_m3_vl_spec_reuse.py
@@ -0,0 +1,266 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +737/-23; `tests/unittest/_torch/models/test_minimax_m3_vl_spec_reuse.py` added +266/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +265/-60; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +39/-12
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3_vl.py`, `tests/unittest/_torch/models/test_minimax_m3_vl_spec_reuse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20176 - [TRTLLM-16963][feat] Enable MiniMax-H3 DiT tensor parallelism

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20176
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/configs/minimax-h3-bf16-2gpu.yaml`, `examples/visual_gen/configs/minimax-h3-bf16-tp2.yaml`; associated commits `a8ce1074a66b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +199/-33, 423 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/visual_gen/configs/minimax-h3-bf16-tp2.yaml` added +15/-0 (15 lines); hunks: -0,0 +1,15; `examples/visual_gen/configs/minimax-h3-bf16-2gpu.yaml` renamed +3/-3 (6 lines); hunks: -1,7 +1,7; -11,9 +11,9 @@ attention_config:; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` modified +15/-10 (25 lines); hunks: -179,15 +179,22 @@ def __init__(self, pipeline_config: DiffusionPipelineConfi...; -218,9 +225,7 @@ def __init__(self, pipeline_config: DiffusionPipelineConfig)...; symbols: __init__, touching `__init__`; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py` modified +4/-5 (9 lines); hunks: -284,6 +284,7 @@ def __init__(; -323,6 +324,7 @@ def __init__(; symbols: __init__, MiniMaxH3Transformer3DModel, touching `__init__, MiniMaxH3Transformer3DModel`.
- Code diff details:
  - `examples/visual_gen/configs/minimax-h3-bf16-tp2.yaml` added +15/-0 (15 lines); hunks: -0,0 +1,15
  - `examples/visual_gen/configs/minimax-h3-bf16-2gpu.yaml` renamed +3/-3 (6 lines); hunks: -1,7 +1,7; -11,9 +11,9 @@ attention_config:
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` modified +15/-10 (25 lines); hunks: -179,15 +179,22 @@ def __init__(self, pipeline_config: DiffusionPipelineConfi...; -218,9 +225,7 @@ def __init__(self, pipeline_config: DiffusionPipelineConfig)...; symbols: __init__
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py` modified +4/-5 (9 lines); hunks: -284,6 +284,7 @@ def __init__(; -323,6 +324,7 @@ def __init__(; symbols: __init__, MiniMaxH3Transformer3DModel
- Key code excerpts:

```diff
diff -- examples/visual_gen/configs/minimax-h3-bf16-tp2.yaml
@@ -0,0 +1,15 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# DiT tensor parallelism on two GPUs; the text encoder stays replicated.
+parallel_config:
+  tp_size: 2
+cuda_graph_config:
diff -- examples/visual_gen/configs/minimax-h3-bf16-2gpu.yaml
@@ -1,7 +1,7 @@
-# 8-GPU BF16 MiniMax-H3 VisualGen configuration using pure Ulysses sequence
+# 2-GPU BF16 MiniMax-H3 VisualGen configuration using pure Ulysses sequence
@@ -11,9 +11,9 @@ attention_config:
-  ulysses_size: 8
+  ulysses_size: 2
-  parallel_vae_size: 8
diff -- tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py
@@ -179,15 +179,22 @@ def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
```

- Extracted files (not manually reviewed):
  - docs: `examples/visual_gen/configs/minimax-h3-bf16-tp2.yaml` added +15/-0; `examples/visual_gen/configs/minimax-h3-bf16-2gpu.yaml` renamed +3/-3
  - runtime: `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` modified +15/-10; `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py` modified +4/-5
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py`, `tensorrt_llm/_torch/visual_gen/models/minimax_h3/transformer_minimax_h3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21080 - [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21080
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`; associated commits `1c661a0927b1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1315/-15, 1477 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +177/-0 (177 lines); hunks: -0,0 +1,177; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +175/-0 (175 lines); hunks: -0,0 +1,175; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` added +174/-0 (174 lines); hunks: -0,0 +1,174.
- Code diff details:
  - `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +177/-0 (177 lines); hunks: -0,0 +1,177
  - `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +175/-0 (175 lines); hunks: -0,0 +1,175
  - `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` added +174/-0 (174 lines); hunks: -0,0 +1,174
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml
@@ -0,0 +1,177 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# MiniMax-M3 NVFP4 + EAGLE3-GQA decode at a fixed long context, for the
+# gen_only_no_context lane: one TP4 gen worker on one GB300 node decodes 1 request
+# of exactly 153600 input / 1024 output random tokens. This is the low-latency end
+# (B=1) of the TP4 gen-only sweep of the MiniMax-M3 ctx-only / gen-only
diff -- tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml
@@ -0,0 +1,175 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# MiniMax-M3 NVFP4 + EAGLE3-GQA decode at a fixed long context, for the
+# gen_only_no_context lane: one TP4 gen worker on one GB300 node decodes 64 requests
+# of exactly 153600 input / 1024 output random tokens. This is the "TP4, 150K
+# context, B64" decode proxy of the MiniMax-M3 ctx-only / gen-only optimization
diff -- tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml
@@ -0,0 +1,174 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +177/-0; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` added +175/-0; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` added +174/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20694 - [None][fix] Load compressed-tensors NVFP4 weights in MiniMax-M3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20694
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py`; associated commits `1f9b707232c1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +294/-56, 428 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` modified +47/-2 (49 lines); hunks: -178,17 +178,24 @@ def test_gate_bias_params_map() -> None:; -201,3 +208,41 @@ def test_load_weights_accepts_base_mapper_without_params_ma...; symbols: test_gate_bias_params_map, test_load_weights_accepts_base_mapper_without_params_map, _make_layerless_model, touching `test_gate_bias_params_map, test_load_weights_accepts_base_mapper_without_params_map, _make_layerless_model`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +5/-0 (5 lines); hunks: -79,6 +79,7; -2993,6 +2994,10 @@ def load_weights(; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` modified +47/-2 (49 lines); hunks: -178,17 +178,24 @@ def test_gate_bias_params_map() -> None:; -201,3 +208,41 @@ def test_load_weights_accepts_base_mapper_without_params_ma...; symbols: test_gate_bias_params_map, test_load_weights_accepts_base_mapper_without_params_map, _make_layerless_model
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +5/-0 (5 lines); hunks: -79,6 +79,7; -2993,6 +2994,10 @@ def load_weights(; symbols: load_weights
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py
@@ -178,17 +178,24 @@ def test_gate_bias_params_map() -> None:
-def test_load_weights_accepts_base_mapper_without_params_map() -> None:
+def _make_layerless_model(model_class: type = MiniMaxM3ForCausalLM) -> MiniMaxM3ForCausalLM:
-    model = object.__new__(MiniMaxM3ForCausalLM)
+    model = object.__new__(model_class)
+    # Set by MiniMaxM3VLForConditionalGeneration.__init__ for text-only configs.
+    model.vision_tower = None
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -79,6 +79,7 @@
+from .checkpoints.hf.weight_mapper import convert_compressed_tensors_nvfp4_weights
@@ -2993,6 +2994,10 @@ def load_weights(
+        # Accept compressed-tensors NVFP4 names before any loader below reads
+        # the dict. Keyed on the tensor names, not on the global quant config:
+        # that is MIXED_PRECISION when NVFP4 covers only some modules.
+        weights = convert_compressed_tensors_nvfp4_weights(weights)
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py` modified +47/-2
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/checkpoints/hf/test_minimaxm3_weight_mapper.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20693 - [None][fix] Derive MiniMax-M3 index-K cache layers from the model config

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20693
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`; associated commits `f7e0b917e370`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +164/-32, 301 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +1/-21 (22 lines); hunks: -55,7 +55,7; -439,26 +439,6 @@ def _validate_sparse_attention_runtime_config(; symbols: _validate_sparse_attention_runtime_config, get_sparse_layer_ids, get_sparse_disable_index_value_layer_ids, touching `_validate_sparse_attention_runtime_config, get_sparse_layer_ids, get_sparse_disable_index_value_layer_ids`; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +89/-0 (89 lines); hunks: -33,6 +33,7; -385,6 +386,94 @@ def test_shared_draft_layer_count_follows_the_base_manager():; symbols: test_shared_draft_layer_count_follows_the_base_manager, _text_config, test_default_sparse_layers_follow_the_text_config, test_default_sparse_layers_log_a_fallback_that_ignores_the_config, touching `test_shared_draft_layer_count_follows_the_base_manager, _text_config, test_default_sparse_layers_follow_the_text_config`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +48/-9 (57 lines); hunks: -54,7 +54,11; -185,6 +189,39 @@ def derive_shared_draft_layout(; symbols: derive_shared_draft_layout, default_sparse_layer_ids, extend_attention_op_pools_for_shared_draft_layers, MiniMaxM3KVCacheManagerV2, touching `derive_shared_draft_layout, default_sparse_layer_ids, extend_attention_op_pools_for_shared_draft_layers`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py` modified +26/-2 (28 lines); hunks: -4,14 +4,15; -24,6 +25,8; symbols: index_head_range, get_sparse_layer_ids, MiniMaxM3SparseParams, build_paged_kv_slot_mapping, touching `index_head_range, get_sparse_layer_ids, MiniMaxM3SparseParams`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +1/-21 (22 lines); hunks: -55,7 +55,7; -439,26 +439,6 @@ def _validate_sparse_attention_runtime_config(; symbols: _validate_sparse_attention_runtime_config, get_sparse_layer_ids, get_sparse_disable_index_value_layer_ids
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +89/-0 (89 lines); hunks: -33,6 +33,7; -385,6 +386,94 @@ def test_shared_draft_layer_count_follows_the_base_manager():; symbols: test_shared_draft_layer_count_follows_the_base_manager, _text_config, test_default_sparse_layers_follow_the_text_config, test_default_sparse_layers_log_a_fallback_that_ignores_the_config
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +48/-9 (57 lines); hunks: -54,7 +54,11; -185,6 +189,39 @@ def derive_shared_draft_layout(; symbols: derive_shared_draft_layout, default_sparse_layer_ids, extend_attention_op_pools_for_shared_draft_layers, MiniMaxM3KVCacheManagerV2
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py` modified +26/-2 (28 lines); hunks: -4,14 +4,15; -24,6 +25,8; symbols: index_head_range, get_sparse_layer_ids, MiniMaxM3SparseParams, build_paged_kv_slot_mapping
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -55,7 +55,7 @@
-from ..attention.backends.sparse.minimax_m3.common import index_head_range
+from ..attention.backends.sparse.minimax_m3.common import get_sparse_layer_ids, index_head_range
@@ -439,26 +439,6 @@ def _validate_sparse_attention_runtime_config(
-def get_sparse_layer_ids(text_config: PretrainedConfig) -> Tuple[List[int], List[int]]:
-    """Return ``(dense_layer_ids, sparse_layer_ids)`` for the M3 text model."""
-    sparse_cfg = getattr(text_config, "sparse_attention_config", None)
diff -- tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py
@@ -33,6 +33,7 @@
+    default_sparse_layer_ids,
@@ -385,6 +386,94 @@ def test_shared_draft_layer_count_follows_the_base_manager():
+def _text_config(sparse_attention_freq):
+    return SimpleNamespace(
+        num_hidden_layers=len(sparse_attention_freq),
+        sparse_attention_config={"sparse_attention_freq": list(sparse_attention_freq)},
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py
@@ -54,7 +54,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +1/-21; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +48/-9; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py` modified +26/-2
  - tests: `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +89/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20695 - [None][fix] MiniMax-M3 VL: forward video metadata so videos get timestamps

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20695
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`, `tests/unittest/_torch/models/test_minimax_m3_vl.py`; associated commits `c4921714774b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +388/-17, 516 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +283/-11 (294 lines); hunks: -21,7 +21,7; -1809,8 +1809,11 @@ def _real_checkpoint_input_processor():; symbols: _real_checkpoint_input_processor, test_real_checkpoint_video_fast_path_matches_processor_input_ids, test_real_checkpoint_two_video_fast_path_matches_processor_input_ids, touching `_real_checkpoint_input_processor, test_real_checkpoint_video_fast_path_matches_processor_input_ids, test_real_checkpoint_two_video_fast_path_matches_processor_input_ids`; `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +104/-6 (110 lines); hunks: -13,6 +13,8; -2014,10 +2016,10 @@ def get_num_tokens_per_video(; symbols: get_num_tokens_per_video, _video_frames, _video_metadata, _video_timestamp_ids, touching `get_num_tokens_per_video, _video_frames, _video_metadata`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +283/-11 (294 lines); hunks: -21,7 +21,7; -1809,8 +1809,11 @@ def _real_checkpoint_input_processor():; symbols: _real_checkpoint_input_processor, test_real_checkpoint_video_fast_path_matches_processor_input_ids, test_real_checkpoint_two_video_fast_path_matches_processor_input_ids
  - `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +104/-6 (110 lines); hunks: -13,6 +13,8; -2014,10 +2016,10 @@ def get_num_tokens_per_video(; symbols: get_num_tokens_per_video, _video_frames, _video_metadata, _video_timestamp_ids
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3_vl.py
@@ -21,7 +21,7 @@
-from typing import Dict, List
+from typing import Any, Dict, List, Tuple
@@ -1809,8 +1809,11 @@ def _real_checkpoint_input_processor():
+@pytest.mark.parametrize("timed", [False, True], ids=["untimed", "timed"])
-def test_real_checkpoint_video_fast_path_matches_processor_input_ids(num_frames: int, side: int):
+def test_real_checkpoint_video_fast_path_matches_processor_input_ids(
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py
@@ -13,6 +13,8 @@
+import math
+import numbers
@@ -2014,10 +2016,10 @@ def get_num_tokens_per_video(
-        ``grid_t * (grid_h*grid_w / merge^2 + 2)``. The brackets are
-        adjacent: the processor prefixes a timestamp only when the video
-        carries fps metadata, and the frame lists handed over here carry
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +283/-11
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +104/-6
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20922 - [TRTLLM-17389][feat] Serve MiniMax-M3.1-Flash with its bundled DSpark drafter

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20922
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/speculative/hw_agnostic/test_minimax_dspark_draft.py`; associated commits `491b920bddd8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +1819/-79, 2318 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/speculative/hw_agnostic/test_minimax_dspark_draft.py` added +628/-0 (628 lines); hunks: -0,0 +1,628; symbols: test_flattened_config_exposes_backbone_and_drafter_fields, _window_config, test_flattened_config_accepts_window_layouts, test_flattened_config_rejects_window_contradictions, touching `test_flattened_config_exposes_backbone_and_drafter_fields, _window_config, test_flattened_config_accepts_window_layouts`; `tensorrt_llm/_torch/models/modeling_dspark.py` modified +326/-11 (337 lines); hunks: -83,20 +83,22 @@ class or the edge would become a cycle.; -106,7 +108,7 @@ class or the edge would become a cycle.; symbols: or, __init__, touching `or, __init__`; `tensorrt_llm/_torch/models/modeling_dflash.py` modified +170/-37 (207 lines); hunks: -1,6 +1,7; -22,6 +23,7; symbols: dspark_layer_window_size, dflash_merge_future_block_attention, dflash_trtllm_windowed_block_attention, declares_lilicorr, touching `dspark_layer_window_size, dflash_merge_future_block_attention, dflash_trtllm_windowed_block_attention`; `tensorrt_llm/_torch/models/_arch_index.py` modified +1/-0 (1 lines); hunks: -45,6 +45,7 @@ def is_builtin_zoo_module(module_name: str) -> bool:; symbols: is_builtin_zoo_module, touching `is_builtin_zoo_module`.
- Code diff details:
  - `tests/unittest/_torch/speculative/hw_agnostic/test_minimax_dspark_draft.py` added +628/-0 (628 lines); hunks: -0,0 +1,628; symbols: test_flattened_config_exposes_backbone_and_drafter_fields, _window_config, test_flattened_config_accepts_window_layouts, test_flattened_config_rejects_window_contradictions
  - `tensorrt_llm/_torch/models/modeling_dspark.py` modified +326/-11 (337 lines); hunks: -83,20 +83,22 @@ class or the edge would become a cycle.; -106,7 +108,7 @@ class or the edge would become a cycle.; symbols: or, __init__
  - `tensorrt_llm/_torch/models/modeling_dflash.py` modified +170/-37 (207 lines); hunks: -1,6 +1,7; -22,6 +23,7; symbols: dspark_layer_window_size, dflash_merge_future_block_attention, dflash_trtllm_windowed_block_attention, declares_lilicorr
  - `tensorrt_llm/_torch/models/_arch_index.py` modified +1/-0 (1 lines); hunks: -45,6 +45,7 @@ def is_builtin_zoo_module(module_name: str) -> bool:; symbols: is_builtin_zoo_module
  - `tensorrt_llm/_torch/pyexecutor/config_utils.py` modified +180/-0 (180 lines); hunks: -849,6 +849,182 @@ def match_nemotron_h_layer_types(model_config, layer_types):; -990,6 +1166,10 @@ def load_pretrained_config(model_name_or_path: str,; symbols: match_nemotron_h_layer_types, build_minimax_dspark_draft_config, load_pretrained_config
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_minimax_dspark_draft.py
@@ -0,0 +1,628 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/modeling_dspark.py
@@ -83,20 +83,22 @@ class or the edge would become a cycle.
-from typing import Dict, List, NamedTuple, Optional
+from typing import Any, Dict, List, NamedTuple, Optional
-from tensorrt_llm.functional import RopeEmbeddingUtils
+from tensorrt_llm.functional import PositionEmbeddingType, RopeEmbeddingUtils
+from ..attention.attention import Attention
+from ..attention.backends.interface import PositionalEmbeddingParams, RopeParams
diff -- tensorrt_llm/_torch/models/modeling_dflash.py
@@ -1,6 +1,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_minimax_dspark_draft.py` added +628/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark.py` modified +326/-11; `tensorrt_llm/_torch/models/modeling_dflash.py` modified +170/-37; `tensorrt_llm/_torch/models/_arch_index.py` modified +1/-0; `tensorrt_llm/_torch/pyexecutor/config_utils.py` modified +180/-0; `tensorrt_llm/_torch/speculative/dflash.py` modified +6/-5; `tensorrt_llm/_torch/speculative/dflash_attention.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/speculative/hw_agnostic/test_minimax_dspark_draft.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20306 - [None][feat] MiniMax-M3 NVFP4 low-latency decode megakernel for modeling_v2 for Blackwell

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20306
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `cpp/tensorrt_llm/kernels/minimaxM3/attnC1.cu`, `cpp/tensorrt_llm/kernels/minimaxM3/attnC1.h`, `cpp/tensorrt_llm/kernels/minimaxM3/attnMega.cu`, `cpp/tensorrt_llm/kernels/minimaxM3/attnMega.h`, `cpp/tensorrt_llm/kernels/minimaxM3/draftStep.cu` and 157 files; associated commits `f405e10b730e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 400 files, +90719/-180, 64832 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/test_modeling_v2_m3_dispatch.py` added +1054/-0 (1054 lines); hunks: -0,0 +1,1054; symbols: _policy, _Log, __init__, log, touching `_policy, _Log, __init__`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py` added +902/-0 (902 lines); hunks: -0,0 +1,902; symbols: _policy, _Log, __init__, log, touching `_policy, _Log, __init__`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/spec/test_modeling_v2_m3_draft_step.py` added +687/-0 (687 lines); hunks: -0,0 +1,687; symbols: _bf16_outward, bounds, midpoint_distance, _winnable, touching `_bf16_outward, bounds, midpoint_distance`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/spec/test_modeling_v2_m3_draft_step.py` added +615/-0 (615 lines); hunks: -0,0 +1,615; symbols: _bf16_outward, bounds, midpoint_distance, _winnable, touching `_bf16_outward, bounds, midpoint_distance`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/test_modeling_v2_m3_dispatch.py` added +1054/-0 (1054 lines); hunks: -0,0 +1,1054; symbols: _policy, _Log, __init__, log
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py` added +902/-0 (902 lines); hunks: -0,0 +1,902; symbols: _policy, _Log, __init__, log
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/spec/test_modeling_v2_m3_draft_step.py` added +687/-0 (687 lines); hunks: -0,0 +1,687; symbols: _bf16_outward, bounds, midpoint_distance, _winnable
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/spec/test_modeling_v2_m3_draft_step.py` added +615/-0 (615 lines); hunks: -0,0 +1,615; symbols: _bf16_outward, bounds, midpoint_distance, _winnable
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/comm/_m3_allreduce_op_matrix.py` added +456/-0 (456 lines); hunks: -0,0 +1,456; symbols: _gen, _spread, _random, _on_rank0
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/test_modeling_v2_m3_dispatch.py
@@ -0,0 +1,1054 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The tp8 decode target's dispatch table (``modeling.py``, imported here as ``dispatch``): its row ranges against the
+catalog cells that certify them and the kernels' own limits, the selection for every decode row count, and the miss /
+uncovered policy.
+CPU only: nothing here launches a kernel.
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py
@@ -0,0 +1,902 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The decode target's dispatch table (``modeling.py``, imported here as ``dispatch``): its row ranges against the
+catalog cells that certify them and the kernels' own limits, the selection for every decode row count, and the miss
+/ uncovered policy.
+CPU only: nothing here launches a kernel.
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/spec/test_modeling_v2_m3_draft_step.py
@@ -0,0 +1,687 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/test_modeling_v2_m3_dispatch.py` added +1054/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py` added +902/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/spec/test_modeling_v2_m3_draft_step.py` added +687/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/spec/test_modeling_v2_m3_draft_step.py` added +615/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/comm/_m3_allreduce_op_matrix.py` added +456/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/comm/_m3_allreduce_op_matrix.py` added +442/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/test_modeling_v2_m3_dispatch.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/spec/test_modeling_v2_m3_draft_step.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/spec/test_modeling_v2_m3_draft_step.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19757 - [#19755][fix] Stream MiniMax-M2 tool-call arguments as deltas

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19757
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/serve/tool_parser/minimax_m2_parser.py`; associated commits `509ef87ffd80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +96/-37, 189 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/serve/tool_parser/minimax_m2_parser.py` modified +44/-37 (81 lines); hunks: -185,14 +185,18 @@ def parse_streaming_increment(self, new_text: str, tools:...; -210,47 +214,49 @@ def parse_streaming_increment(self, new_text: str, tools:...; symbols: parse_streaming_increment, touching `parse_streaming_increment`.
- Code diff details:
  - `tensorrt_llm/serve/tool_parser/minimax_m2_parser.py` modified +44/-37 (81 lines); hunks: -185,14 +185,18 @@ def parse_streaming_increment(self, new_text: str, tools:...; -210,47 +214,49 @@ def parse_streaming_increment(self, new_text: str, tools:...; symbols: parse_streaming_increment
- Key code excerpts:

```diff
diff -- tensorrt_llm/serve/tool_parser/minimax_m2_parser.py
@@ -185,14 +185,18 @@ def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> Streami
+            # Drop the returned prefix so later increments do not re-emit it.
+            self._buffer = current_text[tc_start:]
-            # Check for partial invoke (started but not closed)
+            # Check for a partial invoke (started but not closed) after the
+            # last complete one.
+            partial_start = complete_invocations[-1].end() if complete_invocations else 0
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/serve/tool_parser/minimax_m2_parser.py` modified +44/-37
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/serve/tool_parser/minimax_m2_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20623 - [None][feat] MiniMax-M3 NVFP4 low latency decode megakernel for Rubin (sm_107) TP2 / TP4 / TP8 in modeling_v2

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20623
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `cpp/tensorrt_llm/kernels/minimaxM3/routerGemv.cu`, `cpp/tensorrt_llm/kernels/minimaxM3/routerGemv.h`, `cpp/tensorrt_llm/kernels/minimaxM3/specTail.cu`, `cpp/tensorrt_llm/kernels/minimaxM3Sm107/drafterRopeFp8Kv.cu`, `cpp/tensorrt_llm/kernels/minimaxM3Sm107/drafterRopeFp8Kv.h` and 323 files; associated commits `50745456df3f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 690 files, +140291/-249, 109096 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/kernels/moe/m3_moe_kernel.py` added +3958/-0 (3958 lines); `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/m3_moe/m3_moe16_kernel.py` added +3871/-0 (3871 lines); `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/kernels/gemm/m3_mx_gemv_kernel.py` added +1555/-0 (1555 lines); hunks: -0,0 +1,1555; symbols: num_k_tiles, acc_cols, a_col0, tmem_cols, touching `num_k_tiles, acc_cols, a_col0`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/spec/test_modeling_v2_m3_draft_step.py` added +815/-0 (815 lines); hunks: -0,0 +1,815; symbols: _bf16_outward, bounds, midpoint_distance, _winnable, touching `_bf16_outward, bounds, midpoint_distance`.
- Code diff details:
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/kernels/moe/m3_moe_kernel.py` added +3958/-0 (3958 lines)
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/m3_moe/m3_moe16_kernel.py` added +3871/-0 (3871 lines)
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/kernels/gemm/m3_mx_gemv_kernel.py` added +1555/-0 (1555 lines); hunks: -0,0 +1,1555; symbols: num_k_tiles, acc_cols, a_col0, tmem_cols
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/spec/test_modeling_v2_m3_draft_step.py` added +815/-0 (815 lines); hunks: -0,0 +1,815; symbols: _bf16_outward, bounds, midpoint_distance, _winnable
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/test_modeling_v2_m3_dispatch.py` added +771/-0 (771 lines); hunks: -0,0 +1,771; symbols: _policy, test_every_covered_shape_is_a_certified_cell, test_the_fast_path_names_are_unique, test_the_decode_target_takes_the_gen_workers_batch
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/kernels/gemm/m3_mx_gemv_kernel.py
@@ -0,0 +1,1555 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/spec/test_modeling_v2_m3_draft_step.py
@@ -0,0 +1,815 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GPU test for the m3_draft_step entry (one fused greedy draft pass: the BF16 draft head, streamed from its lossless
+12-bit coding or as BF16 fragments, the cross-rank argmax and the draft loop's bookkeeping), and its tokens against the
+in-tree drafter's head and greedy draft sampling.
+The in-tree path: each rank's LM head shard GEMM (BF16 out), ``LogitsProcessor``'s float cast, then either the argmax
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/test_modeling_v2_m3_dispatch.py
@@ -0,0 +1,771 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/kernels/moe/m3_moe_kernel.py` added +3958/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/m3_moe/m3_moe16_kernel.py` added +3871/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/kernels/gemm/m3_mx_gemv_kernel.py` added +1555/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/spec/test_modeling_v2_m3_draft_step.py` added +815/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/test_modeling_v2_m3_dispatch.py` added +771/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/spec/test_modeling_v2_m3_draft_step.py` added +748/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/spec/test_modeling_v2_m3_draft_step.py` added +695/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/attention/test_modeling_v2_m3_sparse_decode.py` added +668/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/spec/test_modeling_v2_m3_draft_step.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/test_modeling_v2_m3_dispatch.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/spec/test_modeling_v2_m3_draft_step.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/spec/test_modeling_v2_m3_draft_step.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21671 - [https://nvbugs/7028062][fix] Fix MiniMax test subprocess imports

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21671
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/comm/_rank_job.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/comm/_rank_job.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/comm/_rank_job.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/comm/_rank_job.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/comm/_rank_job.py`; associated commits `9529c835c790`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +63/-42, 168 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/comm/_rank_job.py` modified +15/-7 (22 lines); hunks: -53,14 +53,22 @@ def run(entry: str) -> str:; symbols: run, touching `run`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/comm/_rank_job.py` modified +15/-7 (22 lines); hunks: -79,14 +79,22 @@ def run(entry: str, world_size: int) -> str:; symbols: run, touching `run`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/comm/_rank_job.py` modified +11/-7 (18 lines); hunks: -55,17 +55,21 @@ def run(entry: str) -> str:; symbols: run, touching `run`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/comm/_rank_job.py` modified +11/-7 (18 lines); hunks: -55,17 +55,21 @@ def run(entry: str) -> str:; symbols: run, touching `run`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/comm/_rank_job.py` modified +15/-7 (22 lines); hunks: -53,14 +53,22 @@ def run(entry: str) -> str:; symbols: run
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/comm/_rank_job.py` modified +15/-7 (22 lines); hunks: -79,14 +79,22 @@ def run(entry: str, world_size: int) -> str:; symbols: run
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/comm/_rank_job.py` modified +11/-7 (18 lines); hunks: -55,17 +55,21 @@ def run(entry: str) -> str:; symbols: run
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/comm/_rank_job.py` modified +11/-7 (18 lines); hunks: -55,17 +55,21 @@ def run(entry: str) -> str:; symbols: run
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/comm/_rank_job.py` modified +11/-7 (18 lines); hunks: -79,17 +79,21 @@ def run(entry: str, world_size: int) -> str:; symbols: run
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/comm/_rank_job.py
@@ -53,14 +53,22 @@ def run(entry: str) -> str:
-    # The ranks import tensorrt_llm absolutely, and a source checkout is not necessarily installed.
-    # tests/unittest/_torch/modeling_v2/models/minimax_m3/<target>/comm -> repo root.
+    # Match the package resolved by pytest: an unbuilt checkout must not
+    # shadow an installed wheel in rank subprocesses.
-    assert (repo_root / "tensorrt_llm").is_dir(), (
-        f"expected the repo root at {repo_root}, found no tensorrt_llm/ there; "
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/comm/_rank_job.py
@@ -79,14 +79,22 @@ def run(entry: str, world_size: int) -> str:
-    # The ranks import tensorrt_llm absolutely, and a source checkout is not necessarily installed.
-    # tests/unittest/_torch/modeling_v2/models/minimax_m3/<target>/comm -> repo root.
+    # Match the package resolved by pytest: an unbuilt checkout must not
+    # shadow an installed wheel in rank subprocesses.
-    assert (repo_root / "tensorrt_llm").is_dir(), (
-        f"expected the repo root at {repo_root}, found no tensorrt_llm/ there; "
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/comm/_rank_job.py
@@ -55,17 +55,21 @@ def run(entry: str) -> str:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/comm/_rank_job.py` modified +15/-7; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/comm/_rank_job.py` modified +15/-7; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/comm/_rank_job.py` modified +11/-7; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/comm/_rank_job.py` modified +11/-7; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/comm/_rank_job.py` modified +11/-7
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/comm/_rank_job.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/comm/_rank_job.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/comm/_rank_job.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/comm/_rank_job.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20848 - [TRTLLM-17393][perf] MiniMax-M3 sparse attention: trim per-step host work

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20848
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` and 6 files; associated commits `395c65b6aea8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +545/-147, 966 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +207/-13 (220 lines); hunks: -1954,16 +1954,14 @@ def _make_fused_qk_norm_rope_test_config():; -1982,9 +1980,6 @@ def test_horizontal_producer_explicit_caches_match_manager(; symbols: _make_fused_qk_norm_rope_test_config, test_horizontal_producer_explicit_caches_match_manager, _make_horizontal_producer_layer, touching `_make_fused_qk_norm_rope_test_config, test_horizontal_producer_explicit_caches_match_manager, _make_horizontal_producer_layer`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +132/-45 (177 lines); hunks: -348,6 +348,19 @@ def get_text_model_config(; -1562,20 +1575,133 @@ def _fused_fp8_qkv_indexer_norm_rope_kv_insert(; symbols: get_text_model_config, _tensor_view_key, _nvfp4_cache_supports_fused_write, _fused_fp8_qkv_indexer_norm_rope_kv_insert, touching `get_text_model_config, _tensor_view_key, _nvfp4_cache_supports_fused_write`; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` modified +63/-0 (63 lines); hunks: -14,6 +14,7; -531,6 +532,68 @@ def run():; symbols: run, test_sparse_decode_bf16_cache_zero_length_rows_are_zero_not_nan, test_sparse_decode_bf16_cache_cuda_graph_replay_equals_eager, test_msa_prefill_head_major_selector_cuda_graph, touching `run, test_sparse_decode_bf16_cache_zero_length_rows_are_zero_not_nan, test_sparse_decode_bf16_cache_cuda_graph_replay_equals_eager`; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +54/-0 (54 lines); hunks: -104,6 +104,60 @@ def test_msa_metadata_clears_padded_cache_slot_tail(; symbols: test_msa_metadata_clears_padded_cache_slot_tail, test_msa_metadata_stages_query_rows_for_dynamic_kv_lens, test_msa_package_availability_installs_cutlass_compatibility_aliases, touching `test_msa_metadata_clears_padded_cache_slot_tail, test_msa_metadata_stages_query_rows_for_dynamic_kv_lens, test_msa_package_availability_installs_cutlass_compatibility_aliases`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +207/-13 (220 lines); hunks: -1954,16 +1954,14 @@ def _make_fused_qk_norm_rope_test_config():; -1982,9 +1980,6 @@ def test_horizontal_producer_explicit_caches_match_manager(; symbols: _make_fused_qk_norm_rope_test_config, test_horizontal_producer_explicit_caches_match_manager, _make_horizontal_producer_layer
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +132/-45 (177 lines); hunks: -348,6 +348,19 @@ def get_text_model_config(; -1562,20 +1575,133 @@ def _fused_fp8_qkv_indexer_norm_rope_kv_insert(; symbols: get_text_model_config, _tensor_view_key, _nvfp4_cache_supports_fused_write, _fused_fp8_qkv_indexer_norm_rope_kv_insert
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` modified +63/-0 (63 lines); hunks: -14,6 +14,7; -531,6 +532,68 @@ def run():; symbols: run, test_sparse_decode_bf16_cache_zero_length_rows_are_zero_not_nan, test_sparse_decode_bf16_cache_cuda_graph_replay_equals_eager, test_msa_prefill_head_major_selector_cuda_graph
  - `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +54/-0 (54 lines); hunks: -104,6 +104,60 @@ def test_msa_metadata_clears_padded_cache_slot_tail(; symbols: test_msa_metadata_clears_padded_cache_slot_tail, test_msa_metadata_stages_query_rows_for_dynamic_kv_lens, test_msa_package_availability_installs_cutlass_compatibility_aliases
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +11/-29 (40 lines); hunks: -339,7 +339,6 @@ class MiniMaxM3KVCacheManagerV2(KVCacheManagerV2):; -1041,22 +1040,16 @@ def configure_decode_shortcuts(; symbols: MiniMaxM3KVCacheManagerV2, configure_decode_shortcuts, _pool_view, get_block_ids_per_seq
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -1954,16 +1954,14 @@ def _make_fused_qk_norm_rope_test_config():
-@pytest.mark.gpu
-@pytest.mark.skipif(not _has_cuda(), reason="MiniMax-M3 horizontal producer needs CUDA")
-@pytest.mark.parametrize("kv_dtype", ["fp8", "nvfp4"])
-@torch.inference_mode()
-def test_horizontal_producer_explicit_caches_match_manager(
-    monkeypatch: pytest.MonkeyPatch, kv_dtype: str
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -348,6 +348,19 @@ def get_text_model_config(
+# Bound on MiniMaxM3Attention._fused_producer_plans; see _fused_producer_plan.
+_MAX_FUSED_PRODUCER_PLANS = 8
+def _tensor_view_key(
+    tensor: Optional[torch.Tensor],
+) -> Optional[Tuple[int, Tuple[int, ...], Tuple[int, ...], torch.dtype, torch.device]]:
+    """Address and layout of a tensor view, for caching what was validated on it."""
diff -- tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py
@@ -14,6 +14,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +207/-13; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` modified +63/-0; `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py` modified +54/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +132/-45; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +11/-29; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/common.py` modified +18/-11; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +16/-11
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py`, `tests/unittest/_torch/attention/sparse/msa/test_msa_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21832 - [None][test] Remove GLM-5, Qwen3 and DSV4-Pro gen_only perf-sanity cases; add MiniMax-M3, Kimi-K3 and GLM-5.3-Flash cases

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21832
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`; associated commits `c4f5a1685c27`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +528/-276, 1171 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp8_eplb0_eagle3_ccb-NIXL.yaml` added +164/-0 (164 lines); hunks: -0,0 +1,164; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +9/-9 (18 lines); hunks: -1,8 +1,8; -15,13 +15,13; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` modified +4/-4 (8 lines); hunks: -1,8 +1,8; -16,8 +16,8; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +4/-4 (8 lines); hunks: -1,8 +1,8; -14,12 +14,12.
- Code diff details:
  - `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp8_eplb0_eagle3_ccb-NIXL.yaml` added +164/-0 (164 lines); hunks: -0,0 +1,164
  - `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +9/-9 (18 lines); hunks: -1,8 +1,8; -15,13 +15,13
  - `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` modified +4/-4 (8 lines); hunks: -1,8 +1,8; -16,8 +16,8
  - `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +4/-4 (8 lines); hunks: -1,8 +1,8; -14,12 +14,12
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp8_eplb0_eagle3_ccb-NIXL.yaml
@@ -0,0 +1,164 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# MiniMax-M3 NVFP4 + EAGLE3-GQA decode at a fixed long context on eight GPUs. In
+# the gen_only_no_context lane, one TP8 gen worker on two GB300 nodes (one NVLink
+# domain) decodes 1 request of exactly 153600 input / 1024 output random tokens;
+# the e2e lane runs the TP2 ctx worker in front of it. Everything else is
diff -- tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml
@@ -1,8 +1,8 @@
-# MiniMax-M3 NVFP4 + EAGLE3-GQA decode at a fixed long context, for the
-# gen_only_no_context lane: one TP4 gen worker on one GB300 node decodes 1 request
+# MiniMax-M3 NVFP4 + EAGLE3-GQA decode at a fixed long context. In the
+# gen_only_no_context lane, one TP4 gen worker on one GB300 node decodes 1 request
@@ -15,13 +15,13 @@
-# worker) is not started by gen_only_no_context.
diff -- tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml
@@ -1,8 +1,8 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp8_eplb0_eagle3_ccb-NIXL.yaml` added +164/-0; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +9/-9; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml` modified +4/-4; `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml` modified +4/-4
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con1_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con128_ctx1_tp2_gen1_dep8_eplb0_eagle3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_minimax-m3-fp4_150k1k_con64_ctx1_tp2_gen1_tp4_eplb0_eagle3_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20847 - [TRTLLM-17388][feat] MiniMax-M3: load the compressed-tensors NVFP4 MoE packaging

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20847
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/models/modeling_minimaxm3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_kv_size_estimate.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` and 6 files; associated commits `88e0dcb1e41d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1081/-46, 1350 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +550/-1 (551 lines); hunks: -23,6 +23,7; -36,6 +37,7; symbols: test_get_moe_layer_ids_length_mismatch_raises, _make_packaged_text_config, _packaged_vl_config, _expand_packaged_quant_config, touching `test_get_moe_layer_ids_length_mismatch_raises, _make_packaged_text_config, _packaged_vl_config`; `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +6/-0 (6 lines); hunks: -1245,6 +1245,8 @@ def __init__(; -1258,6 +1260,10 @@ def __init__(; symbols: __init__, touching `__init__`; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +115/-0 (115 lines); hunks: -828,3 +828,118 @@ def test_sparse_view_writes_native_hnd_storage_without_cop...; symbols: test_sparse_view_writes_native_hnd_storage_without_copy, test_m3_budget_estimate_covers_actual_paged_buffers, touching `test_sparse_view_writes_native_hnd_storage_without_copy, test_m3_budget_estimate_covers_actual_paged_buffers`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +50/-25 (75 lines); hunks: -533,26 +533,48 @@ def _build_cache_config(self, config):; -848,19 +870,17 @@ def update_resources(self, scheduled_batch, attn_metadata=...; symbols: _build_cache_config, get_layer_bytes_per_token, get_cache_bytes_per_token, update_resources, touching `_build_cache_config, get_layer_bytes_per_token, get_cache_bytes_per_token`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +550/-1 (551 lines); hunks: -23,6 +23,7; -36,6 +37,7; symbols: test_get_moe_layer_ids_length_mismatch_raises, _make_packaged_text_config, _packaged_vl_config, _expand_packaged_quant_config
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +6/-0 (6 lines); hunks: -1245,6 +1245,8 @@ def __init__(; -1258,6 +1260,10 @@ def __init__(; symbols: __init__
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +115/-0 (115 lines); hunks: -828,3 +828,118 @@ def test_sparse_view_writes_native_hnd_storage_without_cop...; symbols: test_sparse_view_writes_native_hnd_storage_without_copy, test_m3_budget_estimate_covers_actual_paged_buffers
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +50/-25 (75 lines); hunks: -533,26 +533,48 @@ def _build_cache_config(self, config):; -848,19 +870,17 @@ def update_resources(self, scheduled_batch, attn_metadata=...; symbols: _build_cache_config, get_layer_bytes_per_token, get_cache_bytes_per_token, update_resources
  - `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +21/-0 (21 lines); hunks: -56,8 +56,29 @@ The `MiniMax-M3-NVFP4` checkpoint uses MXFP8 base layers and...
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -23,6 +23,7 @@
+from typing import Any, Optional, Tuple
@@ -36,6 +37,7 @@
+from utils.util import skip_blackwell_geforce, skip_pre_blackwell
@@ -62,6 +64,9 @@
+from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import (
+    convert_compressed_tensors_nvfp4_weights,
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -1245,6 +1245,8 @@ def __init__(
+                    # Unquantized unless the checkpoint declares per-layer
+                    # entries for the fused names below.
@@ -1258,6 +1260,10 @@ def __init__(
+                # The checkpoint's index_q_proj / index_k_proj load into this
+                # projection; the model's quantization passes match their
+                # per-layer entries and exclusions by these names.
diff -- tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py
@@ -828,3 +828,118 @@ def test_sparse_view_writes_native_hnd_storage_without_copy(monkeypatch):
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +550/-1; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py` modified +115/-0; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_kv_size_estimate.py` modified +8/-2
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +6/-0; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +50/-25
  - docs: `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md` modified +21/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_shared_draft_layers.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_kv_size_estimate.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21815 - [https://nvbugs/7028061][fix] Align MiniMax M3 Eagle3 draft-loop API

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21815
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_modeling_v2_eagle3_worker_api.py`; associated commits `05e221734ddd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +171/-53, 409 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_modeling_v2_eagle3_worker_api.py` modified +133/-37 (170 lines); hunks: -1,8 +1,8; -11,6 +11,8; symbols: _dispatch, _load_dispatch, touching `_dispatch, _load_dispatch`; `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py` modified +19/-7 (26 lines); hunks: -3709,6 +3709,7 @@ def _forward_impl(; -3721,6 +3722,8 @@ def _forward_impl(; symbols: _forward_impl, touching `_forward_impl`; `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/modeling.py` modified +19/-7 (26 lines); hunks: -3429,6 +3429,7 @@ def _forward_impl(; -3441,6 +3442,8 @@ def _forward_impl(; symbols: _forward_impl, touching `_forward_impl`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_modeling_v2_eagle3_worker_api.py` modified +133/-37 (170 lines); hunks: -1,8 +1,8; -11,6 +11,8; symbols: _dispatch, _load_dispatch
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py` modified +19/-7 (26 lines); hunks: -3709,6 +3709,7 @@ def _forward_impl(; -3721,6 +3722,8 @@ def _forward_impl(; symbols: _forward_impl
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/modeling.py` modified +19/-7 (26 lines); hunks: -3429,6 +3429,7 @@ def _forward_impl(; -3441,6 +3442,8 @@ def _forward_impl(; symbols: _forward_impl
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/test_modeling_v2_eagle3_worker_api.py
@@ -1,8 +1,8 @@
-"""Exercise the actual SM107 dispatch methods against the current parent API.
+"""Exercise every MiniMax-M3 target against the current Eagle3 worker API.
-Only the Python dispatch method is loaded, so this contract runs without CUDA.
+Only the dispatch and forward token-buffer selection are loaded, without CUDA.
@@ -11,6 +11,8 @@
+from types import SimpleNamespace
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py
@@ -3709,6 +3709,7 @@ def _forward_impl(
+            next_new_tokens = None
@@ -3721,6 +3722,8 @@ def _forward_impl(
+            # Retain the sequence lengths before draft preparation replaces them.
+            pre_draft_seq_lens = attn_metadata._seq_lens_cuda
@@ -3743,7 +3746,7 @@ def _forward_impl(
-            next_draft_tokens = self._forward_draft_loop(
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/modeling.py
@@ -3429,6 +3429,7 @@ def _forward_impl(
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_modeling_v2_eagle3_worker_api.py` modified +133/-37
  - runtime: `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py` modified +19/-7; `tensorrt_llm/_torch/_experimental/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/modeling.py` modified +19/-7
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_modeling_v2_eagle3_worker_api.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21946 - [https://nvbugs/7054054][fix] Correct MiniMax M3 attention and GEMM validation

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21946
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/modeling.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/attention/test_modeling_v2_m3_draft_attention.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/gemm/test_modeling_v2_m3_pinned_gemm.py` and 9 files; associated commits `dd1e07b9391b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +79/-124, 354 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/gemm/test_modeling_v2_m3_pinned_gemm.py` modified +24/-6 (30 lines); hunks: -1,17 +1,23; -26,9 +32,13; symbols: test_the_pinned_tactic_is_cute_dsl, test_pinned_decision_matches_every_stock_candidate, test_pinned_gemm_is_cute_dsl_and_candidates_within_band, touching `test_the_pinned_tactic_is_cute_dsl, test_pinned_decision_matches_every_stock_candidate, test_pinned_gemm_is_cute_dsl_and_candidates_within_band`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/gemm/test_modeling_v2_m3_pinned_gemm.py` modified +24/-6 (30 lines); hunks: -1,17 +1,23; -29,9 +35,13; symbols: test_the_pinned_tactic_is_cute_dsl, test_pinned_decision_matches_every_stock_candidate, test_pinned_gemm_is_cute_dsl_and_candidates_within_band, touching `test_the_pinned_tactic_is_cute_dsl, test_pinned_decision_matches_every_stock_candidate, test_pinned_gemm_is_cute_dsl_and_candidates_within_band`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/gemm/test_modeling_v2_m3_mxfp8_pinned_gemm.py` modified +16/-7 (23 lines); hunks: -1,8 +1,6; -17,6 +15,9; symbols: test_certified_cells, test_pinned_decision_matches_every_stock_candidate, test_pinned_gemm_is_cute_dsl_and_candidates_within_band, touching `test_certified_cells, test_pinned_decision_matches_every_stock_candidate, test_pinned_gemm_is_cute_dsl_and_candidates_within_band`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/attention/test_modeling_v2_m3_draft_attention.py` modified +1/-12 (13 lines); hunks: -67,18 +67,7 @@ def _rope(x: torch.Tensor, positions: torch.Tensor) -> torch....; symbols: _rope, test_certified_cells, touching `_rope, test_certified_cells`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/gemm/test_modeling_v2_m3_pinned_gemm.py` modified +24/-6 (30 lines); hunks: -1,17 +1,23; -26,9 +32,13; symbols: test_the_pinned_tactic_is_cute_dsl, test_pinned_decision_matches_every_stock_candidate, test_pinned_gemm_is_cute_dsl_and_candidates_within_band
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/gemm/test_modeling_v2_m3_pinned_gemm.py` modified +24/-6 (30 lines); hunks: -1,17 +1,23; -29,9 +35,13; symbols: test_the_pinned_tactic_is_cute_dsl, test_pinned_decision_matches_every_stock_candidate, test_pinned_gemm_is_cute_dsl_and_candidates_within_band
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/gemm/test_modeling_v2_m3_mxfp8_pinned_gemm.py` modified +16/-7 (23 lines); hunks: -1,8 +1,6; -17,6 +15,9; symbols: test_certified_cells, test_pinned_decision_matches_every_stock_candidate, test_pinned_gemm_is_cute_dsl_and_candidates_within_band
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/attention/test_modeling_v2_m3_draft_attention.py` modified +1/-12 (13 lines); hunks: -67,18 +67,7 @@ def _rope(x: torch.Tensor, positions: torch.Tensor) -> torch....; symbols: _rope, test_certified_cells
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/attention/test_modeling_v2_m3_draft_attention.py` modified +1/-12 (13 lines); hunks: -67,18 +67,7 @@ def _rope(x: torch.Tensor, positions: torch.Tensor) -> torch....; symbols: _rope, test_certified_cells
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/gemm/test_modeling_v2_m3_pinned_gemm.py
@@ -1,17 +1,23 @@
-"""GPU test for MX-TAC: the pinned decode-graph MXFP8 decision (CuTe DSL quantize + CuTe DSL GEMM) gives the same bits
-as every other candidate stock's AutoTuner can pick (TRT-LLM quantize, CUTLASS GEMM), the same on every call."""
+"""Test the pinned MXFP8 tactic, its reproducibility, and both stock candidates against the reference."""
+    MXFP8_DECODE_GEMM_TACTIC,
+from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_mxfp8_linear import (
+    mxfp8_reference,
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/gemm/test_modeling_v2_m3_pinned_gemm.py
@@ -1,17 +1,23 @@
-"""GPU test for MX-TAC: the pinned decode-graph MXFP8 decision (CuTe DSL quantize + CuTe DSL GEMM) gives the same bits
-as every other candidate stock's AutoTuner can pick (TRT-LLM quantize, CUTLASS GEMM), the same on every call."""
+"""Test the pinned MXFP8 tactic, its reproducibility, and both stock candidates against the reference."""
+    MXFP8_DECODE_GEMM_TACTIC,
+from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_mxfp8_linear import (
+    mxfp8_reference,
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/gemm/test_modeling_v2_m3_mxfp8_pinned_gemm.py
@@ -1,8 +1,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/gemm/test_modeling_v2_m3_pinned_gemm.py` modified +24/-6; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/gemm/test_modeling_v2_m3_pinned_gemm.py` modified +24/-6; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/gemm/test_modeling_v2_m3_mxfp8_pinned_gemm.py` modified +16/-7; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/attention/test_modeling_v2_m3_draft_attention.py` modified +1/-12; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/attention/test_modeling_v2_m3_draft_attention.py` modified +1/-12; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/attention/test_modeling_v2_m3_draft_attention.py` modified +1/-12
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/modeling.py` modified +4/-4; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/modeling.py` modified +4/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/gemm/test_modeling_v2_m3_pinned_gemm.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/gemm/test_modeling_v2_m3_pinned_gemm.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/gemm/test_modeling_v2_m3_mxfp8_pinned_gemm.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/attention/test_modeling_v2_m3_draft_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21363 - [TRTLLM-17385][feat] MiniMax-M3: host the DSpark drafter's KV in the target's KV cache manager, including disaggregated serving

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21363
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_unified_draft_kv.py`, `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py`; associated commits `05eec3b2ad18`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +2316/-122, 3133 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_unified_draft_kv.py` added +1096/-0 (1096 lines); hunks: -0,0 +1,1096; symbols: _specs, _manager, test_draft_layer_specs_join_the_hybrid_nvfp4_manager, test_only_the_draft_layers_block_offset_rows_are_built, touching `_specs, _manager, test_draft_layer_specs_join_the_hybrid_nvfp4_manager`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +192/-18 (210 lines); hunks: -28,14 +28,16; -65,6 +67,7; symbols: MiniMaxM3KVCacheManagerV2, __init__, touching `MiniMaxM3KVCacheManagerV2, __init__`; `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` modified +106/-2 (108 lines); hunks: -38,7 +38,12; -50,6 +55,9; symbols: _FakeKVCache, _create_manager, _initialize_cache, _verify_cache, touching `_FakeKVCache, _create_manager, _initialize_cache`; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` modified +10/-1 (11 lines); hunks: -221,12 +221,21 @@ def uniform_subpages_per_slot(kv_cache_manager) -> int:; symbols: uniform_subpages_per_slot, touching `uniform_subpages_per_slot`.
- Code diff details:
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_unified_draft_kv.py` added +1096/-0 (1096 lines); hunks: -0,0 +1,1096; symbols: _specs, _manager, test_draft_layer_specs_join_the_hybrid_nvfp4_manager, test_only_the_draft_layers_block_offset_rows_are_built
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +192/-18 (210 lines); hunks: -28,14 +28,16; -65,6 +67,7; symbols: MiniMaxM3KVCacheManagerV2, __init__
  - `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` modified +106/-2 (108 lines); hunks: -38,7 +38,12; -50,6 +55,9; symbols: _FakeKVCache, _create_manager, _initialize_cache, _verify_cache
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` modified +10/-1 (11 lines); hunks: -221,12 +221,21 @@ def uniform_subpages_per_slot(kv_cache_manager) -> int:; symbols: uniform_subpages_per_slot
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_unified_draft_kv.py
@@ -0,0 +1,1096 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py
@@ -28,14 +28,16 @@
+import dataclasses
-from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple
+from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
+    KVCacheLayerOwner,
@@ -65,6 +67,7 @@
+    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
diff -- tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py
@@ -38,7 +38,12 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_unified_draft_kv.py` added +1096/-0; `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py` modified +106/-2
  - runtime: `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +192/-18; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py` modified +10/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_unified_draft_kv.py`, `tests/unittest/disaggregated/test_minimax_m3_kv_transfer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22172 - [None][test] Add coverage for MiniMaxM3SparseForConditionalGeneration

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22172
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/models/test_minimax_m3.py`; associated commits `c88a938bdaa0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +127/-0, 162 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/test_minimax_m3.py` modified +126/-0 (126 lines); hunks: -59,6 +59,7; -74,6 +75,7; symbols: test_registered_conditional_generation_text_forward, touching `test_registered_conditional_generation_text_forward`.
- Code diff details:
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +126/-0 (126 lines); hunks: -59,6 +59,7; -74,6 +75,7; symbols: test_registered_conditional_generation_text_forward
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -59,6 +59,7 @@
+from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
@@ -74,6 +75,7 @@
+    MiniMaxM3VLForConditionalGeneration,
@@ -96,6 +98,7 @@
+    get_registered_model_class,
@@ -120,6 +123,129 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +126/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22486 - [None][chore] Use 50 steps for MiniMax-H3 defaults and quality tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22486
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `examples/visual_gen/models/minimax_h3.py`; associated commits `85c6a02cace3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +50/-26, 160 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` modified +5/-1 (6 lines); hunks: -398,14 +398,18 @@ def setup_parallel_vae(self) -> None:; symbols: setup_parallel_vae, default_generation_params, touching `setup_parallel_vae, default_generation_params`; `examples/visual_gen/models/minimax_h3.py` modified +1/-1 (2 lines); hunks: -75,7 +75,7 @@ def main() -> None:; symbols: main, touching `main`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` modified +5/-1 (6 lines); hunks: -398,14 +398,18 @@ def setup_parallel_vae(self) -> None:; symbols: setup_parallel_vae, default_generation_params
  - `examples/visual_gen/models/minimax_h3.py` modified +1/-1 (2 lines); hunks: -75,7 +75,7 @@ def main() -> None:; symbols: main
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py
@@ -398,14 +398,18 @@ def setup_parallel_vae(self) -> None:
+        dmd_steps = fastvideo_inference.get("dmd_denoising_steps")
+        default_steps = len(dmd_steps) + 1 if dmd_steps is not None else 50
-            "num_inference_steps": int(fastvideo_inference.get("num_inference_steps", 28)),
+            "num_inference_steps": int(
+                fastvideo_inference.get("num_inference_steps", default_steps)
+            ),
diff -- examples/visual_gen/models/minimax_h3.py
@@ -75,7 +75,7 @@ def main() -> None:
-    # Match the reference app's 960x544 canvas and seed; inherit 28 steps and
+    # Match the reference app's 960x544 canvas and seed; inherit 50 steps and
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py` modified +5/-1
  - docs: `examples/visual_gen/models/minimax_h3.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/models/minimax_h3/pipeline_minimax_h3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22261 - [None][feat] Mass merge back MiniMax-M3.1-Flash optimization for Rubin (SM107) to the Modeling V2

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22261
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `cpp/tests/unit_tests/kernels/minimaxM3Prob1AgreementTest.cpp`, `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `examples/configs/curated/minimax-m3.1-flash-latency.yaml`, `examples/configs/curated/minimax-m3.1-flash-throughput.yaml`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/CMakeLists.txt` and 884 files; associated commits `54897c5d5eee`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 916 files, +229349/-5359, 168359 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py` added +9578/-0 (9578 lines); `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/modeling.py` added +7496/-0 (7496 lines); `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py` added +7088/-0 (7088 lines); `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/m3ll/moe_engine_kernel.py` added +5577/-0 (5577 lines).
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py` added +9578/-0 (9578 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/modeling.py` added +7496/-0 (7496 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py` added +7088/-0 (7088 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/m3ll/moe_engine_kernel.py` added +5577/-0 (5577 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2ctx/modeling.py` added +5387/-0 (5387 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py` added +9578/-0; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/modeling.py` added +7496/-0; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py` added +7088/-0; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/m3ll/moe_engine_kernel.py` added +5577/-0; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2ctx/modeling.py` added +5387/-0; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/local_moe/m31_local_moe_kernel.py` added +4345/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22744 - [None][test] Make the MiniMax-M3 malformed-buffer tests order-independent

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22744
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/moe/test_modeling_v2_m3_moe_engine.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py` and 6 files; associated commits `558188356f32`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +12/-0, 54 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0 (2 lines); hunks: -99,6 +99,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) -> None:; symbols: test_malformed_buffers_are_rejected_by_the_call, touching `test_malformed_buffers_are_rejected_by_the_call`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0 (2 lines); hunks: -120,6 +120,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) ->...; symbols: test_malformed_buffers_are_rejected_by_the_call, touching `test_malformed_buffers_are_rejected_by_the_call`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0 (2 lines); hunks: -173,6 +173,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) ->...; symbols: test_malformed_buffers_are_rejected_by_the_call, touching `test_malformed_buffers_are_rejected_by_the_call`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0 (2 lines); hunks: -126,6 +126,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) ->...; symbols: test_malformed_buffers_are_rejected_by_the_call, touching `test_malformed_buffers_are_rejected_by_the_call`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0 (2 lines); hunks: -99,6 +99,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) -> None:; symbols: test_malformed_buffers_are_rejected_by_the_call
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0 (2 lines); hunks: -120,6 +120,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) ->...; symbols: test_malformed_buffers_are_rejected_by_the_call
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0 (2 lines); hunks: -173,6 +173,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) ->...; symbols: test_malformed_buffers_are_rejected_by_the_call
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0 (2 lines); hunks: -126,6 +126,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) ->...; symbols: test_malformed_buffers_are_rejected_by_the_call
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0 (2 lines); hunks: -126,6 +126,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) ->...; symbols: test_malformed_buffers_are_rejected_by_the_call
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py
@@ -99,6 +99,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) -> None:
+    # The first call compiles the state's kernel for that call's buffers: make a valid call first.
+    op(hidden, layer)
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py
@@ -120,6 +120,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) -> None:
+    # The first call compiles the state's kernel for that call's buffers: make a valid call first.
+    op(hidden, layer)
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/moe/test_modeling_v2_m3_moe_engine.py
@@ -173,6 +173,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) -> None:
+    # The first call compiles the state's kernel for that call's buffers: make a valid call first.
+    op(hidden, layer)
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py
@@ -126,6 +126,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) -> None:
+    # The first call compiles the state's kernel for that call's buffers: make a valid call first.
+    op(hidden, layer)
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py
@@ -126,6 +126,8 @@ def test_malformed_buffers_are_rejected_by_the_call(bad) -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py` modified +2/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/ops/moe/test_m31_flash_moe_engine.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp8/ops/moe/test_modeling_v2_m3_moe_engine.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/moe/test_modeling_v2_m3_moe_engine.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/moe/test_modeling_v2_m3_moe_engine.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22479 - [https://nvbugs/7090784][fix] Fix MiniMax M3 fullgraph context warmup

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22479
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/modeling_support.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/gemm/mxfp8_state.py` and 18 files; associated commits `11a2fd631ef4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +1536/-481, 3075 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py` added +437/-0 (437 lines); hunks: -0,0 +1,437; symbols: make_cpu_model, make_model, _AttentionStep, msa_idx_k_cache, touching `make_cpu_model, make_model, _AttentionStep`; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/modeling.py` modified +158/-143 (301 lines); hunks: -17,8 +17,8; -56,8 +56,11; symbols: reset_logged, _record, _router_tc_fp4, _dense_swiglu, touching `reset_logged, _record, _router_tc_fp4`; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/modeling.py` modified +180/-119 (299 lines); hunks: -18,8 +18,8; -54,8 +54,11; symbols: reset_logged, _record, _dense_swiglu, _prebuild_index_scorer, touching `reset_logged, _record, _dense_swiglu`; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/modeling.py` modified +171/-114 (285 lines); hunks: -17,8 +17,8; -47,8 +47,11; symbols: reset_logged, _record, _prebuild_index_scorer_t2sc, _select_target, touching `reset_logged, _record, _prebuild_index_scorer_t2sc`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py` added +437/-0 (437 lines); hunks: -0,0 +1,437; symbols: make_cpu_model, make_model, _AttentionStep, msa_idx_k_cache
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/modeling.py` modified +158/-143 (301 lines); hunks: -17,8 +17,8; -56,8 +56,11; symbols: reset_logged, _record, _router_tc_fp4, _dense_swiglu
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/modeling.py` modified +180/-119 (299 lines); hunks: -18,8 +18,8; -54,8 +54,11; symbols: reset_logged, _record, _dense_swiglu, _prebuild_index_scorer
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/modeling.py` modified +171/-114 (285 lines); hunks: -17,8 +17,8; -47,8 +47,11; symbols: reset_logged, _record, _prebuild_index_scorer_t2sc, _select_target
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/prefill_ops.py` added +164/-0 (164 lines); hunks: -0,0 +1,164; symbols: _PrefillCore, _forget_core, register_prefill_core, _live_core
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py
@@ -0,0 +1,437 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Compile real prefill host dispatch, substituting CPU math for GPU kernels."""
+import dataclasses
+from collections.abc import Callable
+from dataclasses import dataclass
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/modeling.py
@@ -17,8 +17,8 @@
-dispatch state the engine tunes -- and dispatches each step, on the host, from its context count alone
-(``_select_target``):
+dispatch state the engine tunes. The shell passes the step's phase as ``has_context``. Direct core calls
+can derive it from the attention metadata:
@@ -56,8 +56,11 @@
-NVFP4 KV cache, no torch.compile and no piecewise prefill graphs (``_validate_runtime``); text-only input (the vision
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/modeling.py
@@ -18,8 +18,8 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py` added +437/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/test_modeling_v2_m3_capture_boundary.py` modified +77/-31; `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_reporting.py` added +89/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/conftest.py` added +68/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/modeling.py` modified +158/-143; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/modeling.py` modified +180/-119; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/modeling.py` modified +171/-114; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/prefill_ops.py` added +164/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/test_modeling_v2_m3_capture_boundary.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_reporting.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/conftest.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21848 - [None][fix] Fix two synchronization gaps in the MiniMax M3 low-M split-K GEMM

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21848
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/gemm/m3_lowm_splitk.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/kernels/gemm/test_modeling_v2_m3_lowm_splitk_sync.py`; associated commits `c67e03ec3480`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +290/-1, 320 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/minimax_m3/kernels/gemm/test_modeling_v2_m3_lowm_splitk_sync.py` added +270/-0 (270 lines); hunks: -0,0 +1,270; symbols: module, _method, _calls, _callee, touching `module, _method, _calls`; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/gemm/m3_lowm_splitk.py` modified +19/-1 (20 lines); hunks: -30,6 +30,7; -921,6 +922,10 @@ def mma_warp(; symbols: mma_warp, epilog_warp, touching `mma_warp, epilog_warp`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/kernels/gemm/test_modeling_v2_m3_lowm_splitk_sync.py` added +270/-0 (270 lines); hunks: -0,0 +1,270; symbols: module, _method, _calls, _callee
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/gemm/m3_lowm_splitk.py` modified +19/-1 (20 lines); hunks: -30,6 +30,7; -921,6 +922,10 @@ def mma_warp(; symbols: mma_warp, epilog_warp
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/kernels/gemm/test_modeling_v2_m3_lowm_splitk_sync.py
@@ -0,0 +1,270 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Source-level checks of the low-M split-K GEMM's two cross-warp synchronization protocols.
+Both are ordering requirements that an accuracy or timing test cannot pin down: a
+regression shows only when a warp is delayed at the wrong moment (the TMEM release) or
+when a peer CTA's payload is reordered against its barrier completion (the split-K
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/gemm/m3_lowm_splitk.py
@@ -30,6 +30,7 @@
+from cutlass.experimental import primitives as prims
@@ -921,6 +922,10 @@ def mma_warp(
+        # The release arrival must land in phase 1. Made while phase 0 is still
+        # open, it counts toward phase 0, and the parity-1 wait can then pass
+        # before the epilogue has read TMEM.
+        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/kernels/gemm/test_modeling_v2_m3_lowm_splitk_sync.py` added +270/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/gemm/m3_lowm_splitk.py` modified +19/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/kernels/gemm/test_modeling_v2_m3_lowm_splitk_sync.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22633 - [TRTLLM-18290][refactor] Add opt-in Modeling V2 pipelines for MiniMax-H3 and FastH3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22633
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/README.md`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/__init__.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/checkpoint.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/__init__.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention.py` and 92 files; associated commits `6331024f5ba8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 197 files, +23677/-112, 24680 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` added +1947/-0 (1947 lines); hunks: -0,0 +1,1947; symbols: test_h3_offload_components_and_stage_reuse, test_h3_offload_materializes_whole_transformer_on_cpu, test_h3_condition_encoder_enters_vae_offload_context, context, touching `test_h3_offload_components_and_stage_reuse, test_h3_offload_materializes_whole_transformer_on_cpu, test_h3_condition_encoder_enters_vae_offload_context`; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` added +1766/-0 (1766 lines); hunks: -0,0 +1,1766; symbols: _make_model_config, _make_dynamic_fp8_model_config, _make_dynamic_nvfp4_model_config, test_nvfp4_requires_forced_dynamic_activation_quantization, touching `_make_model_config, _make_dynamic_fp8_model_config, _make_dynamic_nvfp4_model_config`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py` added +966/-0 (966 lines); hunks: -0,0 +1,966; symbols: _component_skipped, _check_denoise_step, H3PipelineBase, _request_generator, touching `_component_skipped, _check_denoise_step, H3PipelineBase`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` added +808/-0 (808 lines); hunks: -0,0 +1,808; symbols: MiniMaxH3TransformerOutput, MiniMaxH3StaticContext, sequence_length, _norm_2d, touching `MiniMaxH3TransformerOutput, MiniMaxH3StaticContext, sequence_length`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` added +1947/-0 (1947 lines); hunks: -0,0 +1,1947; symbols: test_h3_offload_components_and_stage_reuse, test_h3_offload_materializes_whole_transformer_on_cpu, test_h3_condition_encoder_enters_vae_offload_context, context
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` added +1766/-0 (1766 lines); hunks: -0,0 +1,1766; symbols: _make_model_config, _make_dynamic_fp8_model_config, _make_dynamic_nvfp4_model_config, test_nvfp4_requires_forced_dynamic_activation_quantization
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py` added +966/-0 (966 lines); hunks: -0,0 +1,966; symbols: _component_skipped, _check_denoise_step, H3PipelineBase, _request_generator
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` added +808/-0 (808 lines); hunks: -0,0 +1,808; symbols: MiniMaxH3TransformerOutput, MiniMaxH3StaticContext, sequence_length, _norm_2d
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/packing.py` added +530/-0 (530 lines); hunks: -0,0 +1,530; symbols: MiniMaxH3PackedSequence, resolve_canvas_size, align_num_frames, video_latent_num_frames
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py
@@ -0,0 +1,1947 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py
@@ -0,0 +1,1766 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py
@@ -0,0 +1,966 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` added +1947/-0; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` added +1766/-0
  - runtime: `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py` added +966/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` added +808/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/packing.py` added +530/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py` added +451/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/ref2va.py` added +408/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention.py` added +388/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22410 - [TRTLLM-16290][feat] Support MiniMax-M3 sparse KV offload

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22410
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/offload.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/kernels/trtllm_gen_dense_decode.py`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` and 14 files; associated commits `7c9685df984a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 63 files, +5719/-720, 9601 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +207/-107 (314 lines); hunks: -56,6 +56,7; -362,9 +363,14 @@ def _tensor_view_key(; symbols: _tensor_view_key, _nvfp4_cache_supports_fused_write, minimax_m3_attn_custom_op_inplace, touching `_tensor_view_key, _nvfp4_cache_supports_fused_write, minimax_m3_attn_custom_op_inplace`; `tests/unittest/_torch/models/test_minimax_m3.py` modified +270/-21 (291 lines); hunks: -22,7 +22,7; -260,13 +260,22 @@ def test_registered_conditional_generation_text_forward():; symbols: test_registered_conditional_generation_text_forward, test_nvfp4_cache_fused_layout_validation, maybe_capture_hidden_states, test_piecewise_attention_boundary_runs_horizontal_producer, touching `test_registered_conditional_generation_text_forward, test_nvfp4_cache_fused_layout_validation, maybe_capture_hidden_states`; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/routing.py` modified +5/-0 (5 lines); hunks: -396,6 +396,11 @@ def route(; symbols: route, touching `route`; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_offload.py` added +1054/-0 (1054 lines); hunks: -0,0 +1,1054; symbols: _ample_host_memory, _manager, test_m3_resident_and_offloaded_transfer_views_match, test_m3_fresh_page_fill_leaves_offloaded_arenas_alone, touching `_ample_host_memory, _manager, test_m3_resident_and_offloaded_transfer_views_match`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +207/-107 (314 lines); hunks: -56,6 +56,7; -362,9 +363,14 @@ def _tensor_view_key(; symbols: _tensor_view_key, _nvfp4_cache_supports_fused_write, minimax_m3_attn_custom_op_inplace
  - `tests/unittest/_torch/models/test_minimax_m3.py` modified +270/-21 (291 lines); hunks: -22,7 +22,7; -260,13 +260,22 @@ def test_registered_conditional_generation_text_forward():; symbols: test_registered_conditional_generation_text_forward, test_nvfp4_cache_fused_layout_validation, maybe_capture_hidden_states, test_piecewise_attention_boundary_runs_horizontal_producer
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/routing.py` modified +5/-0 (5 lines); hunks: -396,6 +396,11 @@ def route(; symbols: route
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_offload.py` added +1054/-0 (1054 lines); hunks: -0,0 +1,1054; symbols: _ample_host_memory, _manager, test_m3_resident_and_offloaded_transfer_views_match, test_m3_fresh_page_fill_leaves_offloaded_arenas_alone
  - `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +269/-33 (302 lines); hunks: -24,14 +24,17; -44,6 +47,7; symbols: MiniMaxM3SparseIndexCache, _require_trtllm_gen_extra_page_route, MiniMaxM3KVCacheManagerV2, MiniMaxM3SparseOffloadMixin
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3.py
@@ -56,6 +56,7 @@
+from ..attention.backends.sparse.minimax_m3.kernels.offload import prepare_write_slots
@@ -362,9 +363,14 @@ def _tensor_view_key(
-    data: torch.Tensor, scales: torch.Tensor, num_heads: int
+    data: torch.Tensor, scales: torch.Tensor, num_heads: int, *, arena: bool = False
-    """Reject invalid HND pools; select fusion only for its packed layout."""
+    """Reject invalid HND pools; select fusion only for its packed layout.
diff -- tests/unittest/_torch/models/test_minimax_m3.py
@@ -22,7 +22,7 @@
-from types import SimpleNamespace
+from types import MethodType, SimpleNamespace
@@ -260,13 +260,22 @@ def test_registered_conditional_generation_text_forward():
+        ("cell_arena", True),
+        ("cell_arena_resident", None),
+        ("cell_arena_partial_cell_planes", None),
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/routing.py
@@ -396,6 +396,11 @@ def route(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minimaxm3.py` modified +207/-107; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/routing.py` modified +5/-0; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/cache_manager.py` modified +269/-33; `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py` modified +136/-5
  - tests: `tests/unittest/_torch/models/test_minimax_m3.py` modified +270/-21; `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_offload.py` added +1054/-0; `tests/unittest/_torch/kernels/parallel_hw_agnostic/test_minimax_m3_nvfp4_horizontal_producer.py` modified +96/-0; `tests/unittest/_torch/kernels/parallel_hw_agnostic/test_minimax_m3_fp8_horizontal_producer.py` modified +77/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/test_minimax_m3.py`, `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_offload.py`, `tests/unittest/_torch/kernels/parallel_hw_agnostic/test_minimax_m3_nvfp4_horizontal_producer.py`, `tests/unittest/_torch/kernels/parallel_hw_agnostic/test_minimax_m3_fp8_horizontal_producer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22940 - [None][test] MiniMax-M3 MSA: prewarm the fmha_sm100 kernels concurrently

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22940
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py`; associated commits `720c7ce80b71`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +84/-0, 134 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` modified +84/-0 (84 lines); hunks: -10,8 +10,11; -345,6 +348,82 @@ def _run(q, k_paged, v_paged, topk_idx, block_table, seq_le...; symbols: _run, _msa_fmha_variants, _prewarm_fmha_variant, msa_kernels_prewarmed, touching `_run, _msa_fmha_variants, _prewarm_fmha_variant`.
- Code diff details:
  - `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` modified +84/-0 (84 lines); hunks: -10,8 +10,11; -345,6 +348,82 @@ def _run(q, k_paged, v_paged, topk_idx, block_table, seq_le...; symbols: _run, _msa_fmha_variants, _prewarm_fmha_variant, msa_kernels_prewarmed
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py
@@ -10,8 +10,11 @@
+import functools
+import warnings
+from concurrent.futures import ThreadPoolExecutor
@@ -345,6 +348,82 @@ def _run(q, k_paged, v_paged, topk_idx, block_table, seq_lens, decode_query_len,
+def _msa_fmha_variants() -> list[tuple]:
+    """The fmha_sm100 kernel variants that the MSA tests in this file launch.
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py` modified +84/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/attention/sparse/msa/test_minimax_m3_sparse_attn_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23090 - [https://nvbugs/7158915][fix] Support MiniMax-M3 SM103 fullgraph prefill

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23090
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py`, `tests/integration/defs/accuracy/modeling_v2/minimax_m3/_common.py`, `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_accuracy.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_capture_boundary.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py` and 6 files; associated commits `02f84e1b1597`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +652/-180, 1314 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py` modified +407/-37 (444 lines); hunks: -5,7 +5,7; -14,6 +14,10; symbols: make_cpu_model, make_model, touching `make_cpu_model, make_model`; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py` modified +201/-132 (333 lines); hunks: -17,8 +17,8; -46,9 +46,12; symbols: require_mode, _log_once, reset_logged, _record, touching `require_mode, _log_once, reset_logged`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_capture_boundary.py` modified +13/-6 (19 lines); hunks: -8,7 +8,7; -20,6 +20,15; symbols: _Core, _Spec, __init__, layer, touching `_Core, _Spec, __init__`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py` modified +10/-1 (11 lines); hunks: -8,6 +8,7; -791,9 +792,17 @@ def test_no_early_fork_past_its_rows_or_off_the_fused_verif...; symbols: test_no_early_fork_past_its_rows_or_off_the_fused_verify, _ProducerCore, _producer_core, test_the_producer_covers_the_tp4_nvfp4_layers_only, touching `test_no_early_fork_past_its_rows_or_off_the_fused_verify, _ProducerCore, _producer_core`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py` modified +407/-37 (444 lines); hunks: -5,7 +5,7; -14,6 +14,10; symbols: make_cpu_model, make_model
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py` modified +201/-132 (333 lines); hunks: -17,8 +17,8; -46,9 +46,12; symbols: require_mode, _log_once, reset_logged, _record
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_capture_boundary.py` modified +13/-6 (19 lines); hunks: -8,7 +8,7; -20,6 +20,15; symbols: _Core, _Spec, __init__, layer
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py` modified +10/-1 (11 lines); hunks: -8,6 +8,7; -791,9 +792,17 @@ def test_no_early_fork_past_its_rows_or_off_the_fused_verif...; symbols: test_no_early_fork_past_its_rows_or_off_the_fused_verify, _ProducerCore, _producer_core, test_the_producer_covers_the_tp4_nvfp4_layers_only
  - `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_accuracy.py` modified +12/-1 (13 lines); hunks: -14,7 +14,8; -36,3 +37,13 @@ def test_gsm8k(self):; symbols: test_gsm8k, test_eagle3_gsm8k_and_acceptance, test_gsm8k_piecewise_cuda_graph, test_eagle3_gsm8k_and_acceptance_piecewise_cuda_graph
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py
@@ -5,7 +5,7 @@
-from types import ModuleType
+from types import ModuleType, SimpleNamespace
@@ -14,6 +14,10 @@
+from tensorrt_llm._torch.model_config import ModelConfig
+from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4 import (
+    modeling as sm103_tp4,
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py
@@ -17,8 +17,8 @@
-dispatch state the engine tunes -- and dispatches each step, on the host, from its context count alone
-(``_select_target``):
+dispatch state the engine tunes. The shell passes the step's phase as ``has_context``; direct core calls can derive
+it from the attention metadata (``_select_target``):
@@ -46,9 +46,12 @@
-MiniMax-M3 MSA sparse attention runtime with the fused five-way QKV/index projection, an FP8 indexer and an FP8 or
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_capture_boundary.py
@@ -8,7 +8,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py` modified +407/-37; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_capture_boundary.py` modified +13/-6; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py` modified +10/-1; `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_accuracy.py` modified +12/-1; `tests/integration/defs/accuracy/modeling_v2/minimax_m3/_common.py` modified +3/-3
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py` modified +201/-132
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/test_prefill_fullgraph.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_capture_boundary.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_modeling_v2_m3_dispatch.py`, `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/test_accuracy.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23013 - [TRTLLM-18291][refactor] Retire MiniMax-H3 Modeling V1 and run DeCo-Attention on V2

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23013
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/README.md`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/__init__.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/dense_attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/sequence_sharder.py` and 21 files; associated commits `ecdc75582755`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 90 files, +1188/-13091, 15676 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py` modified +70/-132 (202 lines); hunks: -2,33 +2,33; -37,151 +37,89 @@ def _checkpoint(path, manifest=None):; symbols: _checkpoint, test_fasth3_rejects_text_encoder_tp_on_one_gpu, test_h3_family_registers_v2_pipeline_with_its_router, touching `_checkpoint, test_fasth3_rejects_text_encoder_tp_on_one_gpu, test_h3_family_registers_v2_pipeline_with_its_router`; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` modified +142/-9 (151 lines); hunks: -29,6 +29,9; -41,14 +44,23; symbols: _cpu_swiglu, _attention_config, test_key_padding_mask_support_tracks_attention_backend, test_padding_support_tracks_attention_backend, touching `_cpu_swiglu, _attention_config, test_key_padding_mask_support_tracks_attention_backend`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/dense_attention.py` modified +108/-13 (121 lines); hunks: -10,16 +10,75; -73,20 +132,29 @@ def __init__(self, config, backend, num_heads, head_dim, la...; symbols: uses_deco_attention, key_padding, _cute_output, __init__, touching `uses_deco_attention, key_padding, _cute_output`; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_distributed_transformer_and_vae.py` modified +73/-24 (97 lines); hunks: -29,7 +29,7; -65,7 +65,16 @@ def _make_model_config(; symbols: _run_rank, _make_model_config, _inputs, _split_fused_qkv, touching `_run_rank, _make_model_config, _inputs`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py` modified +70/-132 (202 lines); hunks: -2,33 +2,33; -37,151 +37,89 @@ def _checkpoint(path, manifest=None):; symbols: _checkpoint, test_fasth3_rejects_text_encoder_tp_on_one_gpu, test_h3_family_registers_v2_pipeline_with_its_router
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` modified +142/-9 (151 lines); hunks: -29,6 +29,9; -41,14 +44,23; symbols: _cpu_swiglu, _attention_config, test_key_padding_mask_support_tracks_attention_backend, test_padding_support_tracks_attention_backend
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/dense_attention.py` modified +108/-13 (121 lines); hunks: -10,16 +10,75; -73,20 +132,29 @@ def __init__(self, config, backend, num_heads, head_dim, la...; symbols: uses_deco_attention, key_padding, _cute_output, __init__
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_distributed_transformer_and_vae.py` modified +73/-24 (97 lines); hunks: -29,7 +29,7; -65,7 +65,16 @@ def _make_model_config(; symbols: _run_rank, _make_model_config, _inputs, _split_fused_qkv
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` modified +77/-14 (91 lines); hunks: -51,8 +51,19; -192,8 +203,18 @@ def _ulysses_mapping(world_size: int) -> SimpleNamespace:; symbols: _ulysses_mapping, test_pipeline_reuses_static_context_across_joint_denoise_steps, load_weights
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py
@@ -2,33 +2,33 @@
-import os
-import sys
-from datetime import timedelta
-import torch.distributed as dist
-import torch.multiprocessing as mp
-from test_common.visual_gen.h3_rollout import H3_V2
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py
@@ -29,6 +29,9 @@
+from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
+    deco_attention as deco_catalog,
+)
@@ -41,14 +44,23 @@
+from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.dense_attention import (
+    H3DenseAttention,
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/dense_attention.py
@@ -10,16 +10,75 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py` modified +70/-132; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` modified +142/-9; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_distributed_transformer_and_vae.py` modified +73/-24; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` modified +77/-14; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_lora.py` modified +71/-0
  - runtime: `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/dense_attention.py` modified +108/-13; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline_registry.py` modified +43/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` modified +23/-14
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_distributed_transformer_and_vae.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23284 - [None][perf] MiniMax-H3 Modeling V2: fused SM100 kernels, cross-block/cross-step AdaLN, VAE overlap, and 50L text encoder

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23284
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/mlp.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/norm.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/sequence_sharder.py` and 27 files; associated commits `eb73644802ec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +8822/-223, 9752 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py` added +1336/-0 (1336 lines); hunks: -0,0 +1,1336; symbols: _round_bf16x2, _regroup_mma_modes, GateUpSwiGLU, __init__, touching `_round_bf16x2, _regroup_mma_modes, GateUpSwiGLU`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_cute.py` added +1055/-0 (1055 lines); hunks: -0,0 +1,1055; symbols: _tile_coord, _round_bf16, _clc_next, _store_sub, touching `_tile_coord, _round_bf16, _clc_next`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py` added +982/-0 (982 lines); hunks: -0,0 +1,982; symbols: Barriers, value_pair, add_square_pairs, rotate_head, touching `Barriers, value_pair, add_square_pairs`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/fused_vae.py` added +869/-0 (869 lines); hunks: -0,0 +1,869; symbols: _minimax_h3_vae_qk_norm_rope_fp16_kernel, launch_vae_qk_norm_rope_fp16, _validate_vae_qk_norm_rope_inputs, _vae_qk_norm_rope_fp16_op, touching `_minimax_h3_vae_qk_norm_rope_fp16_kernel, launch_vae_qk_norm_rope_fp16, _validate_vae_qk_norm_rope_inputs`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py` added +1336/-0 (1336 lines); hunks: -0,0 +1,1336; symbols: _round_bf16x2, _regroup_mma_modes, GateUpSwiGLU, __init__
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_cute.py` added +1055/-0 (1055 lines); hunks: -0,0 +1,1055; symbols: _tile_coord, _round_bf16, _clc_next, _store_sub
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py` added +982/-0 (982 lines); hunks: -0,0 +1,982; symbols: Barriers, value_pair, add_square_pairs, rotate_head
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/fused_vae.py` added +869/-0 (869 lines); hunks: -0,0 +1,869; symbols: _minimax_h3_vae_qk_norm_rope_fp16_kernel, launch_vae_qk_norm_rope_fp16, _validate_vae_qk_norm_rope_inputs, _vae_qk_norm_rope_fp16_op
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` modified +658/-47 (705 lines); hunks: -17,7 +17,7; -34,6 +34,8; symbols: MiniMaxH3TransformerOutput, _tensor_version, MiniMaxH3LayoutInfo, matches_layout
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py
@@ -0,0 +1,1336 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused FFN Gate+Up+SwiGLU kernel.
+SM100 Blackwell persistent warp-specialized 2-CTA CuTe-DSL FFN SwiGLU
+tcgen05 GEMM + fused SwiGLU epilogue (preferred 4x1 cluster, nsub=2, 4 epilogue warp
+groups, A-operand tensor-core collector reuse, L2 evict-first A/C policy) in an opaque
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_cute.py
@@ -0,0 +1,1055 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused QKV GEMM + QK-RMSNorm + Partial RoPE kernel.
+SM100 Blackwell persistent warp-specialized 2-CTA CuTe-DSL QKV+QK-Norm+RoPE
+tcgen05 GEMM with fused per-head Q/K RMSNorm and split-half partial RoPE epilogue
+(outputting contiguous ``(q_out, k_out, v_out)`` directly via TMA stores) in an opaque
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py
@@ -0,0 +1,982 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py` added +1336/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_cute.py` added +1055/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py` added +982/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/fused_vae.py` added +869/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` modified +658/-47; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/adaln_cute.py` added +695/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_cute.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21089 - [TRTLLM-18512][feat] MiniMax-H3 Modeling V2: load pre-quantized NVFP4 / FP8 checkpoints

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21089
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/projection_weights.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/weights.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py`; associated commits `ec10c0199d72`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +380/-30, 530 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` modified +276/-3 (279 lines); hunks: -35,6 +35,10; -244,17 +248,16 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward, test_transformer_rejects_unvalidated_quantization_modes, test_post_load_preserves_dynamic_fp8_projection_weights, test_transformer_keeps_dynamic_fp8_linear_inputs_high_precision, touching `forward, test_transformer_rejects_unvalidated_quantization_modes, test_post_load_preserves_dynamic_fp8_projection_weights`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` modified +65/-22 (87 lines); hunks: -717,19 +717,23 @@ def __init__(; -877,16 +881,55 @@ def __init__(; symbols: __init__, _checkpoint_linear_names, apply_quant_config_exclude_modules, _project, touching `__init__, _checkpoint_linear_names, apply_quant_config_exclude_modules`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/weights.py` modified +15/-2 (17 lines); hunks: -47,13 +47,26 @@ def map_runtime_lora_names(names: dict[str, str]) -> dict[st...; symbols: map_runtime_lora_names, remap_feed_forward_weights, touching `map_runtime_lora_names, remap_feed_forward_weights`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/projection_weights.py` modified +15/-0 (15 lines); hunks: -115,6 +115,20 @@ def load_projection(; -180,6 +194,7 @@ def load_projection(; symbols: load_projection, touching `load_projection`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` modified +276/-3 (279 lines); hunks: -35,6 +35,10; -244,17 +248,16 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward, test_transformer_rejects_unvalidated_quantization_modes, test_post_load_preserves_dynamic_fp8_projection_weights, test_transformer_keeps_dynamic_fp8_linear_inputs_high_precision
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` modified +65/-22 (87 lines); hunks: -717,19 +717,23 @@ def __init__(; -877,16 +881,55 @@ def __init__(; symbols: __init__, _checkpoint_linear_names, apply_quant_config_exclude_modules, _project
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/weights.py` modified +15/-2 (17 lines); hunks: -47,13 +47,26 @@ def map_runtime_lora_names(names: dict[str, str]) -> dict[st...; symbols: map_runtime_lora_names, remap_feed_forward_weights
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/projection_weights.py` modified +15/-0 (15 lines); hunks: -115,6 +115,20 @@ def load_projection(; -180,6 +194,7 @@ def load_projection(; symbols: load_projection
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py` modified +9/-3 (12 lines); hunks: -197,6 +197,8 @@ def __init__(; -236,6 +238,7 @@ def disable_quantization(self):; symbols: __init__, disable_quantization, _fp8, _nvfp4
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py
@@ -35,6 +35,10 @@
+from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
+    linear,
+    projection_weights,
+)
@@ -244,17 +248,16 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-        (QuantAlgo.FP8, False),
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py
@@ -717,19 +717,23 @@ def __init__(
-        if quant_algo is not None and not (
+        dynamic_weights = model_config.dynamic_weight_quant
+        dynamic_supported = (
-            and model_config.dynamic_weight_quant
-        ):
+            and dynamic_weights
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/weights.py
@@ -47,13 +47,26 @@ def map_runtime_lora_names(names: dict[str, str]) -> dict[str, str]:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` modified +276/-3
  - runtime: `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` modified +65/-22; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/weights.py` modified +15/-2; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/projection_weights.py` modified +15/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py` modified +9/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23710 - [None][refactor] Clean up MiniMax-H3 V2 fusion boundaries, global failure latches, and hot-path SM checks

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23710
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/prims_routed.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/trtllm_common.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/mlp.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/vae.py` and 20 files; associated commits `016715b0755a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +903/-354, 1770 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py` modified +133/-0 (133 lines); hunks: -151,3 +151,136 @@ def test_attach_layout_info_rejects_out_of_range_token_tag...; symbols: test_attach_layout_info_rejects_out_of_range_token_tags, test_gated_mlp_respects_down_proj_quant_exclusion, test_adaln_gate_res_norm_mod_can_use_rejects_cpu_tensor, test_gated_mlp_caches_sm_version_in_init_for_fp8_block_swiglu, touching `test_attach_layout_info_rejects_out_of_range_token_tags, test_gated_mlp_respects_down_proj_quant_exclusion, test_adaln_gate_res_norm_mod_can_use_rejects_cpu_tensor`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py` modified +46/-86 (132 lines); hunks: -1,13 +1,10; -24,7 +21,6; symbols: launch, _get_compiled_vae_qkv_qk_rope_cute, _run_vae_qkv_qk_rope_cute, touching `launch, _get_compiled_vae_qkv_qk_rope_cute, _run_vae_qkv_qk_rope_cute`; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_vae.py` modified +113/-0 (113 lines); hunks: -1,13 +1,18; -44,6 +49,114 @@ def test_prepare_audio_vae_decoder_folds_weight_norm_bit_exa...; symbols: test_prepare_audio_vae_decoder_folds_weight_norm_bit_exact, test_create_fused_vae_swiglu_returns_distinct_backend_modules, test_h3_vae_qkv_qk_rope_cute_compile_failure_propagates_and_recovers, _fake_tensor, touching `test_prepare_audio_vae_decoder_folds_weight_norm_bit_exact, test_create_fused_vae_swiglu_returns_distinct_backend_modules, test_h3_vae_qkv_qk_rope_cute_compile_failure_propagates_and_recovers`; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` modified +105/-2 (107 lines); hunks: -57,13 +57,15; -428,6 +430,7 @@ def test_pipeline_keeps_torch_compile_enabled(; symbols: test_pipeline_keeps_torch_compile_enabled, _config, test_modular_manifest_preserves_pipeline_metadata, test_trtllm_attention_rejects_unvalidated_gpu, touching `test_pipeline_keeps_torch_compile_enabled, _config, test_modular_manifest_preserves_pipeline_metadata`.
- Code diff details:
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py` modified +133/-0 (133 lines); hunks: -151,3 +151,136 @@ def test_attach_layout_info_rejects_out_of_range_token_tag...; symbols: test_attach_layout_info_rejects_out_of_range_token_tags, test_gated_mlp_respects_down_proj_quant_exclusion, test_adaln_gate_res_norm_mod_can_use_rejects_cpu_tensor, test_gated_mlp_caches_sm_version_in_init_for_fp8_block_swiglu
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py` modified +46/-86 (132 lines); hunks: -1,13 +1,10; -24,7 +21,6; symbols: launch, _get_compiled_vae_qkv_qk_rope_cute, _run_vae_qkv_qk_rope_cute
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_vae.py` modified +113/-0 (113 lines); hunks: -1,13 +1,18; -44,6 +49,114 @@ def test_prepare_audio_vae_decoder_folds_weight_norm_bit_exa...; symbols: test_prepare_audio_vae_decoder_folds_weight_norm_bit_exact, test_create_fused_vae_swiglu_returns_distinct_backend_modules, test_h3_vae_qkv_qk_rope_cute_compile_failure_propagates_and_recovers, _fake_tensor
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` modified +105/-2 (107 lines); hunks: -57,13 +57,15; -428,6 +430,7 @@ def test_pipeline_keeps_torch_compile_enabled(; symbols: test_pipeline_keeps_torch_compile_enabled, _config, test_modular_manifest_preserves_pipeline_metadata, test_trtllm_attention_rejects_unvalidated_gpu
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/test_minimax_h3_fused_adaln.py` modified +99/-6 (105 lines); hunks: -14,6 +14,10; -59,6 +63,92 @@ def test_fake_adaln_outputs_use_native_contiguous_layout():; symbols: test_fake_adaln_outputs_use_native_contiguous_layout, test_adaln_cute_compile_failure_propagates_and_recovers, _fake_tensor, _boom
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py
@@ -151,3 +151,136 @@ def test_attach_layout_info_rejects_out_of_range_token_tags(monkeypatch):
+@pytest.mark.cpu_only
+def test_gated_mlp_respects_down_proj_quant_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
+    _patch_cpu_ops(monkeypatch)
+    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
+    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
+        linear as h3_linear_mod,
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py
@@ -1,13 +1,10 @@
-"""Blackwell SM100+ CuTe-DSL fused Video VAE QKV GEMM + bias + QK-RMSNorm + partial RoPE.
+"""Blackwell SM100 CuTe-DSL fused Video VAE QKV GEMM + bias + QK-RMSNorm + partial RoPE.
-SM100 Blackwell 2-CTA persistent CLC CuTe-DSL Video VAE QKV+QK-Norm+RoPE kernel
-(``06-vae-qkv-qk-rope``, proven on GB200 at ``477.54 us`` B=16 ``1.569x`` / ``349.57 us`` B=12
-``1.688x``, ``-130.22 ms`` over stock compiled 3x GEMM + 5x Inductor norms/RoPE,
-``parity_pass=True`` with ``rel_l2_vs_stock=3.97e-6``) in a ``torch.compile(fullgraph=True)``
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_vae.py
@@ -1,13 +1,18 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py` modified +133/-0; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_vae.py` modified +113/-0; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` modified +105/-2; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/test_minimax_h3_fused_adaln.py` modified +99/-6; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_qkv_qk_rope.py` modified +83/-0
  - runtime: `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/vae_qkv_qk_rope_cute.py` modified +46/-86; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/adaln_cute.py` modified +39/-57; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/vae.py` modified +46/-45
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_vae.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/test_minimax_h3_fused_adaln.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22263 - [None][feat] Mass merge back MiniMax-M3.1-Flash runtime optimizations for Rubin (SM107)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22263
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp2/selectLong2.cu`, `cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/selectLong2.cu`, `tensorrt_llm/_torch/attention/backends/sparse/minimax_m3/msa_backend.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/fake_ops.py` and 80 files; associated commits `cd49dcbf4497`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 261 files, +15449/-9287, 31396 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/sm107/tp2/autotuner_cache.json` added +292/-0 (292 lines); hunks: -0,0 +1,292; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py` modified +147/-140 (287 lines); hunks: -158,6 +158,7; -175,15 +176,22; symbols: _native_dispatch, DecodePlan, _long_select_dsl_widths, _validate_runtime, touching `_native_dispatch, DecodePlan, _long_select_dsl_widths`; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py` modified +106/-155 (261 lines); hunks: -90,6 +90,9; -143,6 +146,7; symbols: __call__, _build_speculation, touching `__call__, _build_speculation`; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/modeling.py` modified +98/-150 (248 lines); hunks: -24,23 +24,23; -64,7 +64,7; symbols: dep_runtime_hooks, touching `dep_runtime_hooks`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/sm107/tp2/autotuner_cache.json` added +292/-0 (292 lines); hunks: -0,0 +1,292
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py` modified +147/-140 (287 lines); hunks: -158,6 +158,7; -175,15 +176,22; symbols: _native_dispatch, DecodePlan, _long_select_dsl_widths, _validate_runtime
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py` modified +106/-155 (261 lines); hunks: -90,6 +90,9; -143,6 +146,7; symbols: __call__, _build_speculation
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/modeling.py` modified +98/-150 (248 lines); hunks: -24,23 +24,23; -64,7 +64,7; symbols: dep_runtime_hooks
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/moe/megamoe_local/local_impl.py` modified +227/-10 (237 lines); hunks: -24,6 +24,10; -36,6 +40,7; symbols: __init__, _supports_load_balancer, _run_moe, _local_runner
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/sm107/tp2/autotuner_cache.json
@@ -0,0 +1,292 @@
+{
+ "metadata": {
+  "creation_timestamp": 0.0,
+  "device_capability": [
+   10,
+   7
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py
@@ -158,6 +158,7 @@
+from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy, RuntimeHooks
@@ -175,15 +176,22 @@
-from .. import cute_aot, m31_capture_fork, m31_decode_fsel, runtime_hooks_compat
+from .. import cute_aot, m31_capture_fork, m31_decode_fsel
+from ..m31_engine_features import (
+    M31_ENGINE_FEATURES,
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py
@@ -90,6 +90,9 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/sm107/tp2/autotuner_cache.json` added +292/-0; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py` modified +147/-140; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py` modified +106/-155; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/modeling.py` modified +98/-150; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/moe/megamoe_local/local_impl.py` modified +227/-10; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/moe/megamoe_local/local_runner.py` added +219/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_tuning/sm107/tp2/autotuner_cache.json`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/modeling.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23716 - [None][refactor] Split MiniMax-H3 Linear quantization GEMM paths into strategies and remove implicit V1 globals

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23716
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear_strategies.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/quantized_gemm.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline_registry.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_linear_strategies.py` and 9 files; associated commits `fb91bcc589dd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +667/-320, 1202 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear_strategies.py` added +305/-0 (305 lines); hunks: -0,0 +1,305; symbols: _param, _cuda_sm_version, _low_m_runner_for, H3LinearStrategy, touching `_param, _cuda_sm_version, _low_m_runner_for`; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py` modified +35/-256 (291 lines); hunks: -1,42 +1,21; -85,7 +64,11 @@ def forward(self, tensor: torch.Tensor) -> torch.Tensor:; symbols: forward, output_allocation, projection_shard_bounds, Linear, touching `forward, output_allocation, projection_shard_bounds`; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_linear_strategies.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: test_linear_resolves_strategy_and_ignores_v1_globals, test_fp8_block_strategy_packed_flags_follow_sm_version, test_fp8_qdq_strategy_forward_dispatches_scaled_gemm, test_nvfp4_row_parallel_forward_uses_default_backends_and_all_reduce, touching `test_linear_resolves_strategy_and_ignores_v1_globals, test_fp8_block_strategy_packed_flags_follow_sm_version, test_fp8_qdq_strategy_forward_dispatches_scaled_gemm`; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py` modified +24/-0 (24 lines); hunks: -53,6 +53,7 @@ def test_router_warns_when_removed_v1_env_var_is_set(; -65,6 +66,29 @@ def test_router_warns_when_removed_v1_env_var_is_set(; symbols: test_router_warns_when_removed_v1_env_var_is_set, test_router_warns_when_rubin_fp8_env_var_is_set, test_router_selects_target_per_checkpoint, touching `test_router_warns_when_removed_v1_env_var_is_set, test_router_warns_when_rubin_fp8_env_var_is_set, test_router_selects_target_per_checkpoint`.
- Code diff details:
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear_strategies.py` added +305/-0 (305 lines); hunks: -0,0 +1,305; symbols: _param, _cuda_sm_version, _low_m_runner_for, H3LinearStrategy
  - `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py` modified +35/-256 (291 lines); hunks: -1,42 +1,21; -85,7 +64,11 @@ def forward(self, tensor: torch.Tensor) -> torch.Tensor:; symbols: forward, output_allocation, projection_shard_bounds, Linear
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_linear_strategies.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: test_linear_resolves_strategy_and_ignores_v1_globals, test_fp8_block_strategy_packed_flags_follow_sm_version, test_fp8_qdq_strategy_forward_dispatches_scaled_gemm, test_nvfp4_row_parallel_forward_uses_default_backends_and_all_reduce
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py` modified +24/-0 (24 lines); hunks: -53,6 +53,7 @@ def test_router_warns_when_removed_v1_env_var_is_set(; -65,6 +66,29 @@ def test_router_warns_when_removed_v1_env_var_is_set(; symbols: test_router_warns_when_removed_v1_env_var_is_set, test_router_warns_when_rubin_fp8_env_var_is_set, test_router_selects_target_per_checkpoint
  - `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py` modified +4/-8 (12 lines); hunks: -158,17 +158,15 @@ def test_gated_mlp_respects_down_proj_quant_exclusion(monk...; -221,22 +219,20 @@ def test_gated_mlp_caches_sm_version_in_init_for_fp8_block...; symbols: test_gated_mlp_respects_down_proj_quant_exclusion, test_gated_mlp_caches_sm_version_in_init_for_fp8_block_swiglu, _build_mlp
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear_strategies.py
@@ -0,0 +1,305 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Per-quantization GEMM strategies for MiniMax-H3 ``Linear`` projections."""
+from __future__ import annotations
+from typing import TYPE_CHECKING
+import torch
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py
@@ -1,42 +1,21 @@
-import os
+from __future__ import annotations
-import torch.nn.functional as F
-from tensorrt_llm._torch.cute_dsl_utils import (
-    IS_CUTLASS_DSL_AVAILABLE,
-    IS_CUTLASS_DSL_RUBIN_AVAILABLE,
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_linear_strategies.py
@@ -0,0 +1,288 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear_strategies.py` added +305/-0; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/linear.py` modified +35/-256; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/quantized_gemm.py` modified +0/-7; `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline_registry.py` modified +6/-0
  - tests: `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_linear_strategies.py` added +288/-0; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py` modified +24/-0; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py` modified +4/-8; `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` modified +4/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_linear_strategies.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_routing.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23274 - [https://nvbugs/7135737][fix] Select the MiniMax-M3.1 fc-shard cuBLASLt config per device

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23274
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fcShardGemmOp.cpp`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/fake_ops.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/dspark.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/ops/gemm/m31_fc_shard.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/gemm/m31_fc_shard.py` and 6 files; associated commits `81da1522e961`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +732/-316, 1311 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/minimax_m3/ops/gemm/test_m31_flash_fc_shard.py` added +338/-0 (338 lines); hunks: -0,0 +1,338; symbols: _require_sm107, _mapping, fc, shards, touching `_require_sm107, _mapping, fc`; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fcShardGemmOp.cpp` modified +179/-50 (229 lines); hunks: -15,11 +15,14; -32,6 +35,7; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/gemm/m31_fc_shard.py` modified +143/-42 (185 lines); hunks: -4,16 +4,20; -23,46 +27,136; symbols: _family_op, fc_shard_op, fc_heuristic_op, fc_cfg_check_op, touching `_family_op, fc_shard_op, fc_heuristic_op`; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/test_modeling_v2_m31_fc_shard.py` removed +0/-151 (151 lines); hunks: -1,151 +0,0; symbols: _op_or_skip, weight, _inputs, test_every_shard_is_the_full_fc_columns, touching `_op_or_skip, weight, _inputs`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/ops/gemm/test_m31_flash_fc_shard.py` added +338/-0 (338 lines); hunks: -0,0 +1,338; symbols: _require_sm107, _mapping, fc, shards
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fcShardGemmOp.cpp` modified +179/-50 (229 lines); hunks: -15,11 +15,14; -32,6 +35,7
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/gemm/m31_fc_shard.py` modified +143/-42 (185 lines); hunks: -4,16 +4,20; -23,46 +27,136; symbols: _family_op, fc_shard_op, fc_heuristic_op, fc_cfg_check_op
  - `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/test_modeling_v2_m31_fc_shard.py` removed +0/-151 (151 lines); hunks: -1,151 +0,0; symbols: _op_or_skip, weight, _inputs, test_every_shard_is_the_full_fc_columns
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/ops/gemm/m31_fc_shard.py` modified +64/-56 (120 lines); hunks: -3,85 +3,80; -110,20 +105,27 @@ def build(; symbols: fc_shard_op, _probes, FcShard, __init__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/ops/gemm/test_m31_flash_fc_shard.py
@@ -0,0 +1,338 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""FC_SHARD (the MiniMax-M3.1 sm_107 TP4 / TP8 drafters): the drafter's fc as a column shard per rank + an all-gather.
+``FcShard._check`` picks, per row count, the cuBLASLt config whose shard GEMM equals the full fc (the heuristic's
+candidates for the full fc, then ``PINNED_CFG``). Each TP4 and TP8 shard computed with the chosen config equals the
+matching columns of ``torch.nn.functional.linear(x, w)`` for every shard, every row count up to MAX_ROWS, real-scale and
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fcShardGemmOp.cpp
@@ -15,11 +15,14 @@
-// FC_SHARD (MiniMax-M3.1 VR TP8): y[M, N] = x[M, K] @ w[N, K]^T in bf16 (fp32 accumulate) through cuBLASLt with a
-// caller-given algo config (ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID,
-// INNER_SHAPE_ID, CLUSTER_SHAPE_ID). Pinning a column shard of the DSpark drafter's fc to the algo cuBLASLt picks for
-// the full fc makes every output column the same sum of the same K-split partials as the full GEMM, so the shard is
-// bit for bit the matching columns of torch.nn.functional.linear(x, w_full).
+// FC_SHARD (the MiniMax-M3.1 SM107 TP2 / TP4 / TP8 drafters): y[M, N] = x[M, K] @ w[N, K]^T in bf16 (fp32 accumulate)
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/gemm/m31_fc_shard.py
@@ -4,16 +4,20 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/minimax_m3/ops/gemm/test_m31_flash_fc_shard.py` added +338/-0; `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/test_modeling_v2_m31_fc_shard.py` removed +0/-151
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fcShardGemmOp.cpp` modified +179/-50; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/gemm/m31_fc_shard.py` modified +143/-42; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/ops/gemm/m31_fc_shard.py` modified +64/-56; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/dspark.py` modified +6/-5; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/fake_ops.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/minimax_m3/ops/gemm/test_m31_flash_fc_shard.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/test_modeling_v2_m31_fc_shard.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23845 - [None][perf] MiniMax-H3: FA4 tail split, gate_up work slots, per-request row-timestep plan

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23845
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/README.md`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/packing.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py` and 9 files; associated commits `d420e3d96405`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +868/-54, 1142 patch lines available.

- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_minimax_h3_scheduler_packing.py` modified +201/-0 (201 lines); hunks: -27,11 +27,15; -283,6 +287,203 @@ def test_build_row_timesteps_keeps_conditions_pinned() ->...; symbols: test_build_row_timesteps_keeps_conditions_pinned, _small_layout, _long_t2va_layout, _reference_layout
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py` modified +91/-24 (115 lines); hunks: -15,6 +15,8; -1184,6 +1186,52 @@ class SharedStorage:; symbols: SharedStorage, _waves, _slot_rows, _device_sms
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/packing.py` modified +115/-0 (115 lines); hunks: -37,6 +37,8; -393,6 +395,119 @@ def build_row_timesteps(; symbols: build_row_timesteps, _row_timestep_classes, ids, _is_plain_float32
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_ffn_swiglu.py` modified +92/-2 (94 lines); hunks: -81,9 +81,11 @@ def test_h3_ffn_swiglu_cute_compile_failure_propagates_and_re...; -96,7 +98,7 @@ def _fake_kernel(_x: object, _w: object, out: torch.Tensor) ->...; symbols: test_h3_ffn_swiglu_cute_compile_failure_propagates_and_recovers, _boom, _fake_kernel, _fake_get_compiled
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py` modified +48/-18 (66 lines); hunks: -60,10 +60,11; -103,6 +104,46 @@ def _check_denoise_step(velocity: torch.Tensor, name: str,...; symbols: _check_denoise_step, _build_row_timestep_plans, H3PipelineBase, _forward
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py` modified +49/-0 (49 lines); hunks: -20,6 +20,7; -153,6 +154,54 @@ def test_attach_layout_info_rejects_out_of_range_token_tags...; symbols: test_attach_layout_info_rejects_out_of_range_token_tags, test_attach_layout_info_validates_steps_that_share_an_index_tensor, attach, test_gated_mlp_respects_down_proj_quant_exclusion
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` modified +23/-1 (24 lines); hunks: -47,7 +47,11; -1744,6 +1748,8 @@ def test_ref2va_freezes_audio_and_video_conditions(monkeyp...; symbols: test_ref2va_freezes_audio_and_video_conditions, prepare, observe
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` modified +7/-2 (9 lines); hunks: -1041,6 +1041,8 @@ def attach_layout_info(; -1049,8 +1051,11 @@ def attach_layout_info(; symbols: attach_layout_info

```diff
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_minimax_h3_scheduler_packing.py
@@ -27,11 +27,15 @@
+    MINIMAX_H3_KEYFRAME_NOISE_AUG,
+    MiniMaxH3PackedSequence,
+    build_reference_sequence,
+    build_row_timestep_plan,
@@ -283,6 +287,203 @@ def test_build_row_timesteps_keeps_conditions_pinned() -> None:
+def _small_layout(keyframe_anchors: tuple[str, ...] = ()) -> MiniMaxH3PackedSequence:
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py
@@ -15,6 +15,8 @@
+from collections.abc import Callable
@@ -1184,6 +1186,52 @@ class SharedStorage:
+# A work slot is 128 rows per CTA of its cluster: 512 rows with CONFIG's preferred (4, 1) cluster,
+# 256 with the plain (2, 1) cluster. Every slot tile spans 512 weight rows (nsub = 2 output
+# tiles of 128 columns, gate and up), so a launch has ceil(M / slot rows) * 56 slot tiles.
+_CTA_ROWS = 128
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/packing.py
@@ -37,6 +37,8 @@
```

### PR #23848 - [None][perf] MiniMax-H3: peer-write Ulysses exchange and rank-local projections

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23848
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/README.md`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/fa4.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/rank_local_projections.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/sequence_sharder.py` and 19 files; associated commits `9167941e03d4`
- Generated inventory (not a manual audit): GitHub files API, 33 files, +9605/-38, 10044 patch lines available.

- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_push_cute.py` added +1040/-0 (1040 lines); hunks: -0,0 +1,1040; symbols: with, is, push_store_target, _stage_and_push
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write.py` added +992/-0 (992 lines); hunks: -0,0 +1,992; symbols: _one_cpu_thread, _all_to_all_output, _cpu_inputs, test_peer_write_programs_store_where_the_all_to_all_exchange_does
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write_ce.py` added +892/-0 (892 lines); hunks: -0,0 +1,892; symbols: _one_cpu_thread, _exact, _copy_into, test_ce_copies_and_partial_stores_fill_the_output_like_the_plain_store
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_qkv_qk_rope_push.py` added +807/-0 (807 lines); hunks: -0,0 +1,807; symbols: _one_cpu_thread, test_push_destinations_are_this_ranks_rows_of_every_owner, store, test_push_destinations_follow_the_pool_and_alternate_with_peer_write
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_rank_local_projections.py` added +683/-0 (683 lines); hunks: -0,0 +1,683; symbols: _model_config, _build_model, _case, _mapping
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write_multi_gpu.py` added +579/-0 (579 lines); hunks: -0,0 +1,579; symbols: run_ranks, _logic_peer_write_wrapper, test_peer_write_matches_the_all_to_all_exchange, _toy_config
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/_peer_write_fixtures.py` added +569/-0 (569 lines); hunks: -0,0 +1,569; symbols: Memory, __init__, _Address, __add__
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/ulysses_peer_write_attention.py` added +490/-0 (490 lines); hunks: -0,0 +1,490; symbols: _log_decline, H3UlyssesPeerWriteExchanges, __init__, get_exchange

```diff
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_push_cute.py
@@ -0,0 +1,1040 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""MiniMax-H3 SM100 fused QKV GEMM + QK-RMSNorm + partial RoPE that stores into the head owners.
+PUSH variant of ``qkv_qk_rope_cute.py`` for sync Ulysses with the peer-write exchange
+(``tensorrt_llm/_torch/visual_gen/parallel/ulysses_peer_write.py``). The GEMM, the per-head
+RMSNorm, the RoPE and every rounding point are those of ``FusedQKVNormRope``: the kernel class
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write.py
@@ -0,0 +1,992 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""H3 peer-write Ulysses exchange without a GPU: kernel index arithmetic, host logic, selection.
+The kernel tests run the Triton kernels' own program text against a pure-torch stand-in for
+``triton.language`` and compare every stored word with what the all-to-all exchange computes
+(``ulysses_qkv_all_to_all`` for Q/K/V, ``exchange_shards`` for the attention output). The cases
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write_ce.py
@@ -0,0 +1,892 @@
```

### PR #23708 - [TRTLLM-18341][test] Add MiniMax M3.1 Flash two-node stress coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23708
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py`, `tests/integration/defs/stress_test/disaggregated/configs/minimax_m31_flash_1p1d_dep4.yaml`, `tests/unittest/_torch/models/test_minimax_m3_vl.py`; associated commits `105045521efb`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +313/-53, 628 patch lines available.

- `tests/integration/defs/stress_test/disaggregated/configs/minimax_m31_flash_1p1d_dep4.yaml` added +90/-0 (90 lines); hunks: -0,0 +1,90
- `tests/unittest/_torch/models/test_minimax_m3_vl.py` modified +40/-2 (42 lines); hunks: -2683,7 +2683,7 @@ def _serve_style_prompt(tokenizer, text: str, media: Dict[...; -2699,7 +2699,9 @@ def fake_from_pretrained(*args, **kwargs):; symbols: _serve_style_prompt, _tokenizer_only_processor, fake_from_pretrained, test_text_request_needs_no_hf_processor
- `tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py` modified +5/-8 (13 lines); hunks: -2235,19 +2235,16 @@ def call_with_text_prompt(; symbols: call_with_text_prompt

```diff
diff -- tests/integration/defs/stress_test/disaggregated/configs/minimax_m31_flash_1p1d_dep4.yaml
@@ -0,0 +1,90 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+model: MiniMax-M3.1-Flash
+timeouts:
+  case: 10800
+  cleanup: 600
diff -- tests/unittest/_torch/models/test_minimax_m3_vl.py
@@ -2683,7 +2683,7 @@ def _serve_style_prompt(tokenizer, text: str, media: Dict[str, list]) -> dict:
-def _tokenizer_only_processor(monkeypatch, auto_processor_result):
+def _tokenizer_only_processor(monkeypatch, auto_processor_result, *, tokenizer=None):
@@ -2699,7 +2699,9 @@ def fake_from_pretrained(*args, **kwargs):
-    proc = cls(model_path="/m3-model-dir", config=config, tokenizer=_WordTokenizer())
+    if tokenizer is None:
+        tokenizer = _WordTokenizer()
diff -- tensorrt_llm/_torch/models/modeling_minimaxm3_vl.py
@@ -2235,19 +2235,16 @@ def call_with_text_prompt(
```

### PR #23964 - [None][perf] VisualGen FA4: choose the 2-CTA forward per call; MiniMax-H3 asks for it on SM 107

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23964
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/README.md`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/fa4.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_dense_attention.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_dependencies.py`; associated commits `6aa6b254cafa`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +963/-62, 1418 patch lines available.

- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_dense_attention.py` modified +127/-0 (127 lines); hunks: -2,6 +2,8; -13,6 +15,7; symbols: run_sleep, _gpus, capability, _FakeDeviceTensor
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/fa4.py` modified +59/-6 (65 lines); hunks: -10,6 +10,7; -49,9 +50,53 @@ def build(; symbols: build, __init__, _two_cta, _two_cta_on
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_dependencies.py` modified +2/-0 (2 lines); hunks: -89,6 +89,8
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/README.md` modified +1/-0 (1 lines); hunks: -30,6 +30,7 @@ H3-specific deviations from catalog defaults:; symbols: GPUs

```diff
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_dense_attention.py
@@ -2,6 +2,8 @@
+import types
+from unittest.mock import Mock
@@ -13,6 +15,7 @@
+from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import flash_attention_4 as fa4
@@ -48,6 +51,9 @@
+from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/fa4.py
@@ -10,6 +10,7 @@
+from tensorrt_llm.logger import logger
@@ -49,9 +50,53 @@ def build(
-        """Construct ``H3FA4Attention`` from a model config."""
-        del config, layer_idx, module_name, runtime
-        return cls(num_heads=num_heads, head_dim=head_dim)
+        """Construct ``H3FA4Attention`` from a model config; resolves the 2-CTA request for its ``device``."""
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_dependencies.py
@@ -89,6 +89,8 @@
```

### PR #23963 - [None][feat] MiniMax-H3: Ulysses peer write on SM103/SM107 and across hosts; Rubin H3 kernels

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23963
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/README.md`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/ulysses_attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/ulysses_peer_write_attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/ffn_swiglu_cute.py` and 24 files; associated commits `3307e109531e`
- Generated inventory (not a manual audit): GitHub files API, 36 files, +3091/-189, 4285 patch lines available.

- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/gate_up_swiglu_sm107.py` added +910/-0 (910 lines); hunks: -0,0 +1,910; symbols: _scale_to_bf16x2, _st_shared_zero, _ld_shared_volatile, _swiglu_bf16x2
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write.py` modified +398/-13 (411 lines); hunks: -9,7 +9,9; -18,6 +20,7; symbols: run, test_cross_host_pool_declines_growth_without_dropping_its_reservation, test_reservation_the_driver_refused_is_retried_once_by_every_rank, test_peer_write_operator_fakes_give_the_exchanged_shapes
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_qkv_qk_rope.py` modified +226/-2 (228 lines); hunks: -2,14 +2,19; -60,6 +65,111 @@ def test_h3_qkv_qk_norm_rope_guards_reject_ineligible_module...; symbols: test_h3_qkv_qk_norm_rope_guards_reject_ineligible_module_or_cpu, test_h3_qkv_compile_uses_process_target_and_selects_exact_reduction, compile_kernel, test_h3_qkv_local_and_push_require_matching_process_target
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_ffn_swiglu.py` modified +222/-0 (222 lines); hunks: -6,14 +6,24; -44,6 +54,49 @@ def test_h3_gate_up_swiglu_guards_reject_ineligible_projectio...; symbols: test_h3_gate_up_swiglu_guards_reject_ineligible_projection_or_cpu, test_rubin_compile_failure_stays_with_the_projection_that_saw_it, get_compiled, test_rubin_projection_declines_a_different_cute_dsl_target
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_cute.py` modified +180/-31 (211 lines); hunks: -1,9 +1,9; -22,7 +22,7; symbols: _asm, _fma_rn, _mul_rn, _add_rn
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write_multi_host.py` added +207/-0 (207 lines); hunks: -0,0 +1,207; symbols: _launched_across_ranks, ranks_across_hosts, test_peer_write_across_hosts_matches_the_all_to_all_exchange, test_attention_layer_pushes_across_hosts_after_the_text_call
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/ffn_swiglu.py` modified +161/-5 (166 lines); hunks: -1,45 +1,184; -54,6 +193,11 @@ def supports_projection(self, proj) -> bool:; symbols: _is_sm107_device, ffn_swiglu_rubin_available, ffn_swiglu_rubin_projection_ok, _rubin_tensor_layout
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/qkv_qk_rope_push_cute.py` modified +92/-29 (121 lines); hunks: -1,7 +1,7; -46,6 +46,7; symbols: push_store_target, __init__, SharedStorage

```diff
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/gate_up_swiglu_sm107.py
@@ -0,0 +1,910 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# H3 GateUp GEMM and SwiGLU on SM107, with a BF16 projection boundary.
+#
+from collections.abc import Callable
+from typing import Tuple
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write.py
@@ -9,7 +9,9 @@
+import ctypes
+import weakref
@@ -18,6 +20,7 @@
+from cuda.bindings import runtime as cudart
@@ -44,7 +47,9 @@
+from tensorrt_llm._torch.visual_gen.parallel import symm_mem_pool
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_qkv_qk_rope.py
@@ -2,14 +2,19 @@
```

### PR #24194 - [None][fix] Check MPI world size for MiniMax M3.1 Flash TP8 and DEP8 tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24194
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/test_accuracy.py`, `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/test_accuracy.py`; associated commits `879efb460a5b`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +4/-4, 28 patch lines available.

- `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/test_accuracy.py` modified +2/-2 (4 lines); hunks: -37,11 +37,11 @@ class TestModelingV2MiniMaxM31FlashNvfp4Sm107Dep(_MiniMaxM31...; symbols: TestModelingV2MiniMaxM31FlashNvfp4Sm107Dep, test_gsm8k, test_dspark_gsm8k
- `tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/test_accuracy.py` modified +2/-2 (4 lines); hunks: -28,11 +28,11 @@ class TestModelingV2MiniMaxM31FlashNvfp4Sm107Tp8(_MiniMaxM31...; symbols: TestModelingV2MiniMaxM31FlashNvfp4Sm107Tp8, test_gsm8k, test_dspark_gsm8k

```diff
diff -- tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/test_accuracy.py
@@ -37,11 +37,11 @@ class TestModelingV2MiniMaxM31FlashNvfp4Sm107Dep(_MiniMaxM31Target):
-    @pytest.mark.skip_less_device(8)
+    @pytest.mark.skip_less_mpi_world_size(8)
-    @pytest.mark.skip_less_device(8)
+    @pytest.mark.skip_less_mpi_world_size(8)
diff -- tests/integration/defs/accuracy/modeling_v2/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/test_accuracy.py
@@ -28,11 +28,11 @@ class TestModelingV2MiniMaxM31FlashNvfp4Sm107Tp8(_MiniMaxM31Target):
-    @pytest.mark.skip_less_device(8)
+    @pytest.mark.skip_less_mpi_world_size(8)
-    @pytest.mark.skip_less_device(8)
+    @pytest.mark.skip_less_mpi_world_size(8)
```

### PR #24029 - [None][feat] MiniMax-M3.1-Flash sm103 DEP4 context ModelCore

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24029
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/csrc/msaCtxInsertOp.cpp`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/csrc/msaCtxInsertSm103.cu`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/csrc/msaCtxInsertSm103.h` and 41 files; associated commits `6cd249f6cc22`
- Generated inventory (not a manual audit): GitHub files API, 45 files, +10916/-5, 11040 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/msa_ctx/k2q_persist.py` added +841/-0 (841 lines); hunks: -0,0 +1,841; symbols: apply
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/kernels/moe_tail.py` added +767/-0 (767 lines); hunks: -0,0 +1,767; symbols: _num_threads, _aligned, TopkReduceSharedAddKernel, __init__
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/modeling.py` added +761/-0 (761 lines); hunks: -0,0 +1,761; symbols: _eager, _c1_sink, _c1_skip_bf16, _c1_attach
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/msa_ctx/core.py` added +649/-0 (649 lines); hunks: -0,0 +1,649; symbols: and, SparseAttentionForwardNvfp4KvSm100, _epilogue_step, _m31_exit_cta_if_no_work
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/expert_placement.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: _slots, check_moe_layers, _slot_of_expert, permute_expert_weights
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/csrc/msaCtxInsertSm103.cu` added +503/-0 (503 lines); hunks: -0,0 +1,503
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/kernels/norm_nvfp4.py` added +484/-0 (484 lines); hunks: -0,0 +1,484; symbols: nvfp4_sf_and_output_scale, bf16x8_scaled_to_e2m1x8, FusedAddRMSNormNVFP4Kernel, __init__
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/msa_ctx/scorer.py` added +469/-0 (469 lines); hunks: -0,0 +1,469; symbols: _StepPlan, _interface, check_config, host_inputs

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/msa_ctx/k2q_persist.py
@@ -0,0 +1,841 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# MV2-EXCEPTION(kernel): CUDA source appended to the packaged build_k2q_csr.cu, which has no persistent entry.
+# ruff: noqa: E501  (CUDA source lines, kept as written)
+"""Persistent, LPT-ordered k2q CSR build in one cooperative launch (`run_build_k2q_csr_lpt_persist`).
+:func:`apply` inserts `CUDA_SOURCE` before the packaged `PYBIND11_MODULE` block and `PYBIND_DEF` inside it.
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/kernels/moe_tail.py
@@ -0,0 +1,767 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-FileCopyrightText: Copyright (c) 2023-2026 by FlashInfer team.
+# SPDX-License-Identifier: Apache-2.0
+#
+# The rows kernel below extends the fused add + RMSNorm kernel derived from FlashInfer
+# (https://github.com/flashinfer-ai/flashinfer, flashinfer/norm/kernels/fused_add_rmsnorm.py), licensed under the
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/modeling.py
@@ -0,0 +1,761 @@
```

### PR #23797 - [None][feat] Add opt-in SeaCache for MiniMax-H3 text-to-video with audio

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23797
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/pipeline.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py`, `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` and 6 files; associated commits `964e0435e172`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +512/-65, 833 patch lines available.

- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` modified +212/-3 (215 lines); hunks: -17,10 +17,13; -30,6 +33,7; symbols: test_pipeline_runs_generation_in_inference_mode, test_h3_seacache_request_scope, ObservedController, step
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py` modified +92/-51 (143 lines); hunks: -17,6 +17,7; -1230,11 +1231,17 @@ def forward(; symbols: forward, run_stack
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` modified +124/-1 (125 lines); hunks: -15,6 +15,9; -25,6 +28,7; symbols: forward, test_stack_cache_normalizes_reused_rows_for_video_and_audio, track_input, check_released
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py` modified +71/-2 (73 lines); hunks: -20,6 +20,7; -30,12 +31,14; symbols: H3PipelineBase, _request_generator, __init__
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/pipeline.py` modified +2/-0 (2 lines); hunks: -50,6 +50,8; symbols: MiniMaxH3Pipeline, __init__
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_dependencies.py` modified +2/-0 (2 lines); hunks: -17,6 +17,7; -62,6 +63,7

```diff
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py
@@ -17,10 +17,13 @@
+from collections.abc import Callable
+from typing import Any
+from unittest.mock import Mock
@@ -30,6 +33,7 @@
+from tensorrt_llm._torch.visual_gen.cache import seacache
@@ -41,6 +45,9 @@
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/transformer.py
@@ -17,6 +17,7 @@
+from collections.abc import Callable
@@ -1230,11 +1231,17 @@ def forward(
+        stack_cache: Callable[[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]], torch.Tensor]
+        | None = None,
+        ``stack_cache`` takes the local padded ``[batch, sequence, hidden]`` rows
+        and the callable for the block stack before final normalization. It
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py
@@ -15,6 +15,9 @@
```

### PR #24184 - [None][feat] MiniMax-M3.1 sm103: MSA v1 dependency and shared family kernels

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24184
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fusedSoftmaxToppOp.cpp`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fusedSoftmaxToppSm103.cu`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fusedSoftmaxToppSm103.h`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/fake_ops.py` and 8 files; associated commits `621d3dad1daa`
- Generated inventory (not a manual audit): GitHub files API, 18 files, +5009/-15, 2181 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fusedSoftmaxToppSm103.cu` added +1073/-0 (1073 lines); hunks: -0,0 +1,1073
- `tests/unittest/_torch/modeling_v2/models/minimax_m3/msa/test_msa_v1_build_utils.py` added +412/-0 (412 lines); hunks: -0,0 +1,412; symbols: test_the_cache_root_follows_torch_extensions_dir, test_generated_files_are_published_whole, test_readers_see_the_old_file_until_publication, paused_replace
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/m31_fused_softmax_topp.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: fused_softmax_topp_op, _device_index, prebuild, _sm_count
- `tests/unittest/_torch/modeling_v2/models/minimax_m3/ops/test_m31_fused_softmax_topp.py` added +140/-0 (140 lines); hunks: -0,0 +1,140; symbols: no_family_library, missing, test_a_build_without_the_family_library_has_no_op, _FakeDevices
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fusedSoftmaxToppOp.cpp` added +100/-0 (100 lines); hunks: -0,0 +1,100
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fusedSoftmaxToppSm103.h` added +55/-0 (55 lines); hunks: -0,0 +1,55
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/fake_ops.py` modified +2/-0 (2 lines); hunks: -713,6 +713,8 @@ def _router_half_pin_fake(x, weight):; symbols: _router_half_pin_fake
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/CMakeLists.txt` modified +1/-0 (1 lines); hunks: -41,6 +41,7 @@ set_source_files_properties(

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/fusedSoftmaxToppSm103.cu
@@ -0,0 +1,1073 @@
+/*
+ * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+ * SPDX-License-Identifier: Apache-2.0
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/msa/test_msa_v1_build_utils.py
@@ -0,0 +1,412 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The MSA v1 host logic that needs no GPU: the JIT cache root, the atomic publication of generated files, and the
+CUDA Graph capture rules of the decode wrappers (on simulated devices and captures)."""
+import contextlib
+import threading
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/m31_fused_softmax_topp.py
@@ -0,0 +1,151 @@
```

### PR #24035 - [None][feat] MiniMax-M3.1-Flash sm103 DEP16/DEP32 generation ModelCore

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24035
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/markovSamplingOp.cpp`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/markovSamplingSm107.cu`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/m31/markovSamplingSm107.h`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/__init__.py` and 104 files; associated commits `0464b4eb8bd1`
- Generated inventory (not a manual audit): GitHub files API, 124 files, +28298/-43, 25734 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/layers/kernels/dense_blockscaled_gemm_weight_first.py` added +1813/-0 (1813 lines); hunks: -0,0 +1,1813; symbols: Sm100BlockScaledPersistentDenseGemmWeightFirstKernel, __init__, _setup_attributes, grid_clusters
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/attention/qkv_producer_fold_gemm.py` added +1737/-0 (1737 lines); hunks: -0,0 +1,1737; symbols: _asm_f32, fmul_rn, fadd_rn, ffma_rn
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/layers/kernels/m31_d16p_norm.py` added +1248/-0 (1248 lines); hunks: -0,0 +1,1248; symbols: _reshape, D16PFusedAddRMSNormMXFP8Kernel, __init__, kernel
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/layers/kernels/m31_moe_tail.py` added +1104/-0 (1104 lines); hunks: -0,0 +1,1104; symbols: sf_numel, _num_threads, _aligned, _TopkReduceSharedAdd
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/layerRouterChain.cu` added +1098/-0 (1098 lines); hunks: -0,0 +1,1098
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/spec/markov_vp.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: _trap_if, _word, _low, _bump_kernel
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/layers/decoder.py` added +819/-0 (819 lines); hunks: -0,0 +1,819; symbols: _plain_norm, _mxfp8_consumer, _decode_rows, _capture_hook_sums_pair
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/layers/kernels/solopt_mxfp8_pins.py` added +666/-0 (666 lines); hunks: -0,0 +1,666; symbols: note_early_producer, _take_early_producer, prequantized_early_producer, pins_allowed

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/layers/kernels/dense_blockscaled_gemm_weight_first.py
@@ -0,0 +1,1813 @@
+# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: BSD-3-Clause
+# Redistribution and use in source and binary forms, with or without
+# modification, are permitted provided that the following conditions are met:
+# 1. Redistributions of source code must retain the above copyright notice, this
+# list of conditions and the following disclaimer.
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/attention/qkv_producer_fold_gemm.py
@@ -0,0 +1,1737 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: BSD-3-Clause
+"""The QKV GEMM of a decode step with the sparse layers' producer in its epilogue (MiniMax-M3.1-Flash, sm_103 DEP).
+A decode step otherwise runs the QKV projection on the pinned weight-first MXFP8 GEMM
+(`layers/kernels/dense_blockscaled_gemm_weight_first.py`), which writes the packed BF16 QKV rows, and then the decode
+producer (`csrc/attnDecodeProducer.cu`), which reads them back and writes q and index-q (FP8) and the step's K, V and
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/layers/kernels/m31_d16p_norm.py
@@ -0,0 +1,1248 @@
```

### PR #23934 - [TRTLLM-17266][refactor] Register tool and reasoning parsers with shared NameRegistry and add DeepSeek-V3.1 / MiniMax-M2 auto coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23934
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/llmapi/reasoning/minimax_m3.py`, `tensorrt_llm/serve/parsers/tool/minimax_m2_parser.py`, `tensorrt_llm/serve/parsers/tool/minimax_m3_parser.py`, `tensorrt_llm/serve/tool_parser/minimax_m2_parser.py`, `tensorrt_llm/serve/tool_parser/minimax_m3_parser.py`; associated commits `7f4a8c18431e`
- Generated inventory (not a manual audit): GitHub files API, 137 files, +12170/-8599, 22610 patch lines available.

- `tensorrt_llm/serve/tool_parser/minimax_m2_parser.py` modified +11/-306 (317 lines); hunks: -1,311 +1,16; symbols: _get_param_types, _parse_param_value, MiniMaxM2ToolParser, __init__
- `tensorrt_llm/serve/tool_parser/minimax_m3_parser.py` modified +10/-219 (229 lines); hunks: -1,225 +1,16; symbols: _get_param_type, _coerce_value, MiniMaxM3ToolParser, __init__
- `tensorrt_llm/llmapi/reasoning/minimax_m3.py` added +190/-0 (190 lines); hunks: -0,0 +1,190; symbols: MiniMaxM3ReasoningParser, resolve_unmarked_prompt, __init__, parse
- `tensorrt_llm/serve/parsers/tool/minimax_m2_parser.py` added +337/-0 (337 lines); hunks: -0,0 +1,337; symbols: _get_param_types, _is_json_finite, _parse_param_value, MiniMaxM2ToolParser
- `tensorrt_llm/serve/parsers/tool/minimax_m3_parser.py` added +228/-0 (228 lines); hunks: -0,0 +1,228; symbols: _get_param_type, _coerce_value, MiniMaxM3ToolParser, __init__

```diff
diff -- tensorrt_llm/serve/tool_parser/minimax_m2_parser.py
@@ -1,311 +1,16 @@
-# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+"""Compatibility shim for tensorrt_llm.serve.parsers.tool.minimax_m2_parser. Add new code there."""
-import json
-import re
-from typing import Any, Dict, List, Optional
diff -- tensorrt_llm/serve/tool_parser/minimax_m3_parser.py
@@ -1,225 +1,16 @@
+"""Compatibility shim for tensorrt_llm.serve.parsers.tool.minimax_m3_parser. Add new code there."""
-import json
-import re
-from typing import Any, Dict, List, Optional
+import warnings
-from tensorrt_llm.logger import logger
diff -- tensorrt_llm/llmapi/reasoning/minimax_m3.py
@@ -0,0 +1,190 @@
```

### PR #24085 - [None][feat] MiniMax-M3.1-Flash sm103 TP4/TP8 decode ModelCores

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24085
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `cpp/tensorrt_llm/kernels/moe/trtllmGen/routing/RoutingMiniMax2SingleCta.cu`, `cpp/tensorrt_llm/kernels/moe/trtllmGen/routing/RoutingMiniMax2SingleCta.h`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/gemm/m31_mx_gemv_qk_norm_rope_kernel.py`, `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/__init__.py` and 252 files; associated commits `ccf7253a6265`
- Generated inventory (not a manual audit): GitHub files API, 263 files, +68377/-84, 52740 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/ops/m3_moe/m3_moe_kernel.py` added +5006/-0 (5006 lines)
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/ops/m3_moe/m3_moe_kernel_b2lag.py` added +4727/-0 (4727 lines)
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/modeling.py` added +3760/-0 (3760 lines)
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/modeling.py` added +3010/-0 (3010 lines)
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/ops/mx_gemv/d16p_qkvfold_kernel.py` added +1693/-0 (1693 lines); hunks: -0,0 +1,1693; symbols: num_k_tiles, acc_cols, a_col0, tmem_cols
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/ops/triton_sparse_decode.py` added +1664/-0 (1664 lines); hunks: -0,0 +1,1664; symbols: MergeMxfp8, __init__, buffers, _e2m1x2_to_f16x2
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/dspark.py` added +1481/-0 (1481 lines); hunks: -0,0 +1,1481; symbols: _capture_copy, _ar_norm_log_once, _od_take_pushed, _drafter_ar_norm_op
- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/ops/mx_gemv/m3_mx_gemv_kernel.py` added +1241/-0 (1241 lines); hunks: -0,0 +1,1241; symbols: num_k_tiles, acc_cols, a_col0, tmem_cols

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4/ops/mx_gemv/d16p_qkvfold_kernel.py
@@ -0,0 +1,1693 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/ops/triton_sparse_decode.py
@@ -0,0 +1,1664 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-License-Identifier: Apache-2.0
+# Vendored from vLLM (Apache-2.0):
+# https://github.com/vllm-project/vllm/blob/6f91edf96d3f3272945809c04702380053bff4de/vllm/models/minimax_m3/common/ops/sparse_attn.py
+"""Triton block-sparse GQA decode attention for MiniMax-M3.
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/dspark.py
@@ -0,0 +1,1481 @@
```

### PR #23706 - [https://nvbugs/7224546][fix] Preserve MiniMax-H3 offload parity

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23706
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/vae.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/pipeline.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/text_encoder_tp.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py`, `tests/integration/defs/visual_gen/modeling_v2/minimax_h3/h3_pipeline/test_minimax_h3_offload.py` and 9 files; associated commits `bf51c907527b`
- Generated inventory (not a manual audit): GitHub files API, 13 files, +1819/-137, 2358 patch lines available.

- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` modified +655/-6 (661 lines); hunks: -17,22 +17,26; -70,6 +74,7; symbols: _pinned_encoder_handoff, pin, encode_on_cpu, tensor_on_cpu
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/pipeline.py` modified +82/-77 (159 lines); hunks: -33,6 +33,7; -86,7 +87,6 @@ def __init__(self, pipeline_config: DiffusionPipelineConfig) -...; symbols: __init__, _broadcast_tensor_from_rank0, _try_load_and_encode_hf_text_encoder, _encode_text_tokens
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/_pipeline_fixtures.py` modified +114/-0 (114 lines); hunks: -15,20 +15,134; symbols: _InjectedInterrupt, _CheckpointTextEncoder, __init__, dtype
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_vae.py` modified +72/-0 (72 lines); hunks: -8,12 +8,19; -35,6 +42,7; symbols: test_prepare_audio_vae_decoder_folds_weight_norm_bit_exact, test_post_load_audio_offload_preserves_cuda_weight_norm, reject_later_transfer, test_create_fused_vae_swiglu_returns_distinct_backend_modules
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/vae.py` modified +31/-11 (42 lines); hunks: -544,29 +544,49 @@ def _prepare_vae_decoder(vae: TiledAutoencoderKLMiniMaxH3,...; symbols: _prepare_vae_decoder, _prepare_audio_vae_decoder
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_text_encoder_offload.py` added +41/-0 (41 lines); hunks: -0,0 +1,41; symbols: test_managed_text_encoder_vision_handoff_uses_cuda, check_forward
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/text_encoder_tp.py` modified +2/-0 (2 lines); hunks: -195,6 +195,8 @@ def get(key):; symbols: get, MiniMaxH3TensorParallelTextEncoder, __init__
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py` modified +1/-1 (2 lines); hunks: -503,7 +503,7 @@ def post_load_weights(self) -> None:; symbols: post_load_weights

```diff
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py
@@ -17,22 +17,26 @@
-from collections.abc import Callable
-from contextlib import contextmanager
+import sys
+from collections.abc import Callable, Generator, Iterator
+from concurrent.futures import Future
+from contextlib import contextmanager, nullcontext
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/pipeline.py
@@ -33,6 +33,7 @@
+from ..components.text_encoder import encode_text_tokens
@@ -86,7 +87,6 @@ def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
-        self._text_encoder_is_fused = False
@@ -269,81 +269,91 @@ def _broadcast_tensor_from_rank0(
-    def _try_load_and_encode_hf_text_encoder(
-        self,
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/_pipeline_fixtures.py
@@ -15,20 +15,134 @@
```

### PR #23550 - [#22891][fix] Address MiniMax-H3 V2 attention, FP8 descale, sharder, and DeCo follow-ups

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23550
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/__init__.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/base.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/cute_fmha.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/deco.py` and 28 files; associated commits `5633007666b3`
- Generated inventory (not a manual audit): GitHub files API, 57 files, +3018/-701, 5304 patch lines available.

- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_dense_attention.py` modified +492/-240 (732 lines); hunks: -3,7 +3,9; -25,6 +27,7; symbols: test_layer_boundary_and_adapter_signatures_reject_unaccepted_inputs, test_h3_dense_attention_padding, test_h3_quant_ignore_and_ignore_steps_cpu, test_h3_deco_unpadded_ignore_steps_cuda
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py` modified +465/-25 (490 lines); hunks: -910,9 +910,10 @@ def test_pipeline_reuses_static_context_across_joint_denois...; -923,18 +924,18 @@ def test_pipeline_clears_denoise_step_on_all_dispatcher_va...; symbols: test_pipeline_reuses_static_context_across_joint_denoise_steps, test_pipeline_clears_denoise_step_on_all_dispatcher_variants, test_pipeline_passes_step_context_explicitly_across_dispatcher_variants, _wrap_prepare
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py` modified +283/-0 (283 lines); hunks: -3,6 +3,7; -329,3 +330,285 @@ def _record_swiglu_block_fp8(inp: torch.Tensor) -> torch.T...; symbols: _record_swiglu_block_fp8, test_h3_cudnn_ignore_shares_caches_without_mutating_model_config, test_h3_transformer_propagates_step_context_and_cuda_graph_extra_keys, _spy_quant
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/dispatch.py` modified +156/-22 (178 lines); hunks: -6,20 +6,26; -92,6 +98,24 @@ def takes_token_tags(attention_config: AttentionConfig) -> bool:; symbols: takes_token_tags, takes_step_context, _scheduled_sparse_spec, create_h3_attention
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_distributed_transformer_and_vae.py` modified +118/-0 (118 lines); hunks: -359,6 +359,124 @@ def test_h3_ulysses_and_parallel_vae(; symbols: test_h3_ulysses_and_parallel_vae, _logic_h3_deco_ulysses_quant_exclusions, _build_config, test_h3_deco_ulysses_quant_exclusions
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/scheduled_quant.py` added +106/-0 (106 lines); hunks: -0,0 +1,106; symbols: H3ScheduledQuantAttention, __init__, resolve_adapter, support_fused_qkv
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/pipeline.py` modified +71/-35 (106 lines); hunks: -45,7 +45,7; -206,16 +206,9 @@ def __init__(self, pipeline_config: DiffusionPipelineConfig...; symbols: __init__, _iter_attention_runtimes, _publish_denoise_step, _release_attention_runtimes
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_prims_selection.py` modified +36/-54 (90 lines); hunks: -6,10 +6,11; -50,21 +51,18 @@ def available(layer):; symbols: available, test_dense_prims_rejects_skip_softmax_at_load, test_h3_dense_prims_policy, test_routed_sage_passes_quantization_recipe

```diff
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_dense_attention.py
@@ -3,7 +3,9 @@
-from unittest.mock import Mock
+from collections.abc import Callable
+from types import SimpleNamespace
+from unittest.mock import Mock, patch
@@ -25,6 +27,7 @@
+    H3DeCoUnquantizedAttention,
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/h3_pipeline/test_minimax_h3_pipeline.py
@@ -910,9 +910,10 @@ def test_pipeline_reuses_static_context_across_joint_denoise_steps(ignore_linear
-def test_pipeline_clears_denoise_step_on_all_dispatcher_variants() -> None:
+def test_pipeline_passes_step_context_explicitly_across_dispatcher_variants() -> None:
+        H3StepContext,
@@ -923,18 +924,18 @@ def test_pipeline_clears_denoise_step_on_all_dispatcher_variants() -> None:
-    observed_prepare_steps: list[tuple[str, tuple[int, int] | None]] = []
-    observed_forward_steps: list[tuple[str, tuple[int, int] | None]] = []
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_v2_fusion.py
@@ -3,6 +3,7 @@
```

### PR #24441 - [None][perf] MiniMax-H3: add Blackwell SM100/SM103 CuTe-DSL 2-CTA DiT attention

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24441
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/README.md`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/cute_fmha.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/ulysses_peer_write_attention.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/dit_attn_cute.py`, `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/dit_attn_cute.py` and 12 files; associated commits `1e640a7f2273`
- Generated inventory (not a manual audit): GitHub files API, 15 files, +3714/-53, 4060 patch lines available.

- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/dit_attn_cute.py` added +1815/-0 (1815 lines); hunks: -0,0 +1,1815; symbols: DitAttnWorkspaceProvider, get_workspace, tmem_after_wait, tmem_before_arrive
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_dit_attn_cute.py` added +885/-0 (885 lines); hunks: -0,0 +1,885; symbols: _float64_reference_and_elem_scale, _assert_bf16_rounding_bounds, _expected_certified, _expected_retry_flags
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/dit_attn_cute.py` added +405/-0 (405 lines); hunks: -0,0 +1,405; symbols: _resolve_device, _cluster_slots, _tensor_byte_span, _is_shd_head_slice
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/attention_adapters/cute_fmha.py` modified +266/-11 (277 lines); hunks: -1,18 +1,24; -60,10 +66,53 @@ def run_cute_fmha(; symbols: run_cute_fmha, _sdpa_prefix_output, _validate_valid_seq_len, _log_dit_attn_active
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_minimax_h3_transformer.py` modified +113/-1 (114 lines); hunks: -180,6 +180,116 @@ def capture_runtime(inner: object, **kwargs: object) -> ob...; -1385,7 +1495,9 @@ def _attention_config(backend: str) -> AttentionConfig:; symbols: capture_runtime, test_pipeline_dense_cutedsl_ulysses_reaches_h3_dit_attn_cute, _PassthroughUlysses, __init__
- `tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/ulysses_peer_write_attention.py` modified +45/-21 (66 lines); hunks: -8,14 +8,14; -27,13 +27,13; symbols: _supports_peer_write, _inputs_decline, _peer_write_decline, _peer_write_attend_ce_output
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write_ce.py` modified +46/-10 (56 lines); hunks: -26,16 +26,15; -54,6 +53,7; symbols: wrap
- `tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/components/test_ulysses_peer_write_multi_gpu.py` modified +34/-0 (34 lines); hunks: -27,6 +27,9; -544,6 +547,37 @@ def call(forward, kwargs):; symbols: call

```diff
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/kernels/dit_attn_cute.py
@@ -0,0 +1,1815 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Blackwell SM100/SM103 CuTe-DSL 2-CTA BF16 dense self-attention kernel for MiniMax-H3.
+Implements non-causal BF16 ``head_dim=128`` attention using 2-CTA ``tcgen05`` cluster MMA
+with FP32 score and output accumulation. When polynomial ``exp2`` is enabled (SM100
+default), Pass 1 certifies head norms and splits two of eight chunks onto cubic ``exp2``.
diff -- tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/test_dit_attn_cute.py
@@ -0,0 +1,885 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+from __future__ import annotations
+import math
+from types import SimpleNamespace
+from unittest.mock import patch
diff -- tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops/dit_attn_cute.py
@@ -0,0 +1,405 @@
```

### PR #24568 - [None][chore] MiniMax-M3.1 MSA: Remove decode functionality no longer needed

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24568
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/msa/msa_decode.py`, `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/test_dep_attention_planning.py`; associated commits `beaf6ff06473`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +88/-422, 908 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/msa/msa_decode.py` modified +0/-13 (13 lines); hunks: -182,19 +182,6 @@ def _run_sparse(; symbols: _run_sparse
- `tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/test_dep_attention_planning.py` modified +11/-0 (11 lines); hunks: -192,3 +192,14 @@ def test_decode_entry_point_declines_a_misaligned_q_before_...; symbols: test_decode_entry_point_declines_a_misaligned_q_before_planning, test_decode_options_build_on_the_staged_package

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/msa/msa_decode.py
@@ -182,19 +182,6 @@ def _run_sparse(
-        if nvfp4_args:
-            from .kernels import msa_v1_decode
-            # Opt-in MiniMax MSA-v1 Q8KV4 kernel; it declines any call outside
-            # its contract, and the kernels below run instead.
-            if msa_v1_decode.is_enabled() and msa_v1_decode.try_decode(
-                *decode_args,
diff -- tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/test_dep_attention_planning.py
@@ -192,3 +192,14 @@ def test_decode_entry_point_declines_a_misaligned_q_before_planning(
+@pytest.mark.parametrize("world_size, fold", [(16, False), (32, True)])
+def test_decode_options_build_on_the_staged_package(world_size, fold):
+    """The DEP decode options construct on the staged msa_v1_q8kv4 package, with the 32-rank low-row fold."""
+    options = q8kv4_decode.decode_options(world_size)
+    assert (options.ctas_per_sm, options.balance_static, options.low_row_fold_legacy) == (
+        2,
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
