# vLLM Hunyuan V4 (Hy4) Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `benchmarks/kernels/benchmark_hy_v4_ihc.py` | [#58509](https://github.com/vllm-project/vllm/pull/58509) |
| `recipes/models/tencent/Hy4-flash.yaml` | [#68295](https://github.com/vllm-project/vllm/pull/68295), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70004](https://github.com/vllm-project/vllm/pull/70004) |
| `recipes/models/tencent/Hy4-preview.yaml` | no retained PR matched this path |
| `recipes/models/tencent/Hy4.1-flash.yaml` | [#77372](https://github.com/vllm-project/vllm/pull/77372) |
| `recipes/models/tencent/Hy4.yaml` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#68844](https://github.com/vllm-project/vllm/pull/68844), [#70004](https://github.com/vllm-project/vllm/pull/70004), [#71822](https://github.com/vllm-project/vllm/pull/71822) |
| `rust/src/chat/src/multimodal/models/hy_v4_vl.rs` | [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs` | [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `rust/src/chat/src/multimodal/models/hy_v4_vl/sampling.rs` | [#68296](https://github.com/vllm-project/vllm/pull/68296) |
| `rust/src/chat/tests/grammar_replay/Hy4.txt` | no retained PR matched this path |
| `rust/src/parser/src/unified/hy/hy_v4.rs` | [#54160](https://github.com/vllm-project/vllm/pull/54160) |
| `tests/kernels/test_hy_v4_flash_kernels.py` | [#68770](https://github.com/vllm-project/vllm/pull/68770), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69404](https://github.com/vllm-project/vllm/pull/69404), [#69573](https://github.com/vllm-project/vllm/pull/69573) |
| `tests/kernels/test_hy_v4_sparse_decode.py` | [#68770](https://github.com/vllm-project/vllm/pull/68770) |
| `tests/models/hy_v4/test_dfly_config.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70004](https://github.com/vllm-project/vllm/pull/70004), [#77374](https://github.com/vllm-project/vllm/pull/77374) |
| `tests/models/hy_v4/test_flash_decode_bench_config.py` | [#68651](https://github.com/vllm-project/vllm/pull/68651), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70300](https://github.com/vllm-project/vllm/pull/70300) |
| `tests/models/hy_v4/test_flash_dp_config.py` | [#68661](https://github.com/vllm-project/vllm/pull/68661) |
| `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py` | [#68365](https://github.com/vllm-project/vllm/pull/68365), [#71530](https://github.com/vllm-project/vllm/pull/71530), [#77117](https://github.com/vllm-project/vllm/pull/77117) |
| `tests/models/hy_v4/test_hy_v4_mrope.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70926](https://github.com/vllm-project/vllm/pull/70926) |
| `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69573](https://github.com/vllm-project/vllm/pull/69573), [#70004](https://github.com/vllm-project/vllm/pull/70004) |
| `tests/models/hy_v4/test_sequence_parallel.py` | [#67659](https://github.com/vllm-project/vllm/pull/67659), [#69780](https://github.com/vllm-project/vllm/pull/69780), [#70004](https://github.com/vllm-project/vllm/pull/70004), [#70305](https://github.com/vllm-project/vllm/pull/70305) |
| `tests/models/hy_v4/test_shardq_sinks.py` | [#67490](https://github.com/vllm-project/vllm/pull/67490), [#70004](https://github.com/vllm-project/vllm/pull/70004) |
| `tests/models/hy_v4/test_triton_ihc.py` | [#58509](https://github.com/vllm-project/vllm/pull/58509) |
| `tests/models/hy_v4_flash/__init__.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `tests/models/hy_v4_flash/test_rocm_modules.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69573](https://github.com/vllm-project/vllm/pull/69573) |
| `tests/models/hy_v4_flash/test_rocm_sparse_indices.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69573](https://github.com/vllm-project/vllm/pull/69573) |
| `tests/models/hy_v4_flash/test_sm120_sink.py` | [#68387](https://github.com/vllm-project/vllm/pull/68387), [#76153](https://github.com/vllm-project/vllm/pull/76153), [#77374](https://github.com/vllm-project/vllm/pull/77374) |
| `tests/models/hy_v4_flash/test_sm120_sink_gpu.py` | [#68387](https://github.com/vllm-project/vllm/pull/68387) |
| `tests/models/multimodal/processing/test_hy_v4.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69426](https://github.com/vllm-project/vllm/pull/69426) |
| `tests/tool_parsers/test_hy_v4_tool_parser.py` | no retained PR matched this path |
| `vllm/models/hy_v4/__init__.py` | [#54160](https://github.com/vllm-project/vllm/pull/54160), [#54405](https://github.com/vllm-project/vllm/pull/54405), [#57526](https://github.com/vllm-project/vllm/pull/57526), [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4/amd/__init__.py` | [#57526](https://github.com/vllm-project/vllm/pull/57526) |
| `vllm/models/hy_v4/amd/aiter_mla_sparse.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70004](https://github.com/vllm-project/vllm/pull/70004) |
| `vllm/models/hy_v4/amd/attention.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70004](https://github.com/vllm-project/vllm/pull/70004) |
| `vllm/models/hy_v4/amd/dfly.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70004](https://github.com/vllm-project/vllm/pull/70004), [#71212](https://github.com/vllm-project/vllm/pull/71212), [#77374](https://github.com/vllm-project/vllm/pull/77374) |
| `vllm/models/hy_v4/amd/dfly_speculator.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4/amd/hc.py` | [#58509](https://github.com/vllm-project/vllm/pull/58509) |
| `vllm/models/hy_v4/amd/model.py` | [#57526](https://github.com/vllm-project/vllm/pull/57526), [#58509](https://github.com/vllm-project/vllm/pull/58509), [#64763](https://github.com/vllm-project/vllm/pull/64763), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69013](https://github.com/vllm-project/vllm/pull/69013), [#70004](https://github.com/vllm-project/vllm/pull/70004), [#71212](https://github.com/vllm-project/vllm/pull/71212), [#71603](https://github.com/vllm-project/vllm/pull/71603), [#77419](https://github.com/vllm-project/vllm/pull/77419) |
| `vllm/models/hy_v4/amd/triton_ihc.py` | [#58509](https://github.com/vllm-project/vllm/pull/58509) |
| `vllm/models/hy_v4/common/__init__.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4/common/dfly_inputs.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4/common/dfly_speculator.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70300](https://github.com/vllm-project/vllm/pull/70300), [#71287](https://github.com/vllm-project/vllm/pull/71287), [#77374](https://github.com/vllm-project/vllm/pull/77374) |
| `vllm/models/hy_v4/common/dfly_target_reuse.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70300](https://github.com/vllm-project/vllm/pull/70300), [#71212](https://github.com/vllm-project/vllm/pull/71212) |
| `vllm/models/hy_v4/common/mm_preprocess.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4/common/mrope.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70926](https://github.com/vllm-project/vllm/pull/70926) |
| `vllm/models/hy_v4/common/sequence_parallel.py` | [#70004](https://github.com/vllm-project/vllm/pull/70004) |
| `vllm/models/hy_v4/common/vision.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69676](https://github.com/vllm-project/vllm/pull/69676) |
| `vllm/models/hy_v4/common/vl_cudagraph.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69573](https://github.com/vllm-project/vllm/pull/69573) |
| `vllm/models/hy_v4/common/vl_model.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69676](https://github.com/vllm-project/vllm/pull/69676) |
| `vllm/models/hy_v4/dfly_config.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68387](https://github.com/vllm-project/vllm/pull/68387), [#68689](https://github.com/vllm-project/vllm/pull/68689), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69274](https://github.com/vllm-project/vllm/pull/69274), [#70004](https://github.com/vllm-project/vllm/pull/70004), [#77117](https://github.com/vllm-project/vllm/pull/77117), [#77374](https://github.com/vllm-project/vllm/pull/77374) |
| `vllm/models/hy_v4/nvidia/__init__.py` | [#54160](https://github.com/vllm-project/vllm/pull/54160) |
| `vllm/models/hy_v4/nvidia/attention.py` | [#54160](https://github.com/vllm-project/vllm/pull/54160), [#57811](https://github.com/vllm-project/vllm/pull/57811), [#67490](https://github.com/vllm-project/vllm/pull/67490), [#67659](https://github.com/vllm-project/vllm/pull/67659), [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68387](https://github.com/vllm-project/vllm/pull/68387), [#68770](https://github.com/vllm-project/vllm/pull/68770), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#71212](https://github.com/vllm-project/vllm/pull/71212) |
| `vllm/models/hy_v4/nvidia/dfly.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69274](https://github.com/vllm-project/vllm/pull/69274), [#71212](https://github.com/vllm-project/vllm/pull/71212), [#77374](https://github.com/vllm-project/vllm/pull/77374) |
| `vllm/models/hy_v4/nvidia/dfly_speculator.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68651](https://github.com/vllm-project/vllm/pull/68651), [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4/nvidia/flashmla_sparse.py` | [#54160](https://github.com/vllm-project/vllm/pull/54160), [#67490](https://github.com/vllm-project/vllm/pull/67490), [#68770](https://github.com/vllm-project/vllm/pull/68770), [#70004](https://github.com/vllm-project/vllm/pull/70004), [#77117](https://github.com/vllm-project/vllm/pull/77117) |
| `vllm/models/hy_v4/nvidia/hc.py` | [#54160](https://github.com/vllm-project/vllm/pull/54160), [#68770](https://github.com/vllm-project/vllm/pull/68770), [#69780](https://github.com/vllm-project/vllm/pull/69780) |
| `vllm/models/hy_v4/nvidia/indexer_fusion.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296) |
| `vllm/models/hy_v4/nvidia/model.py` | [#54160](https://github.com/vllm-project/vllm/pull/54160), [#67659](https://github.com/vllm-project/vllm/pull/67659), [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68770](https://github.com/vllm-project/vllm/pull/68770), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69013](https://github.com/vllm-project/vllm/pull/69013), [#69780](https://github.com/vllm-project/vllm/pull/69780), [#70004](https://github.com/vllm-project/vllm/pull/70004), [#70300](https://github.com/vllm-project/vllm/pull/70300), [#71212](https://github.com/vllm-project/vllm/pull/71212), [#71603](https://github.com/vllm-project/vllm/pull/71603), [#77419](https://github.com/vllm-project/vllm/pull/77419), ... (13 total) |
| `vllm/models/hy_v4/nvidia/moe.py` | [#54160](https://github.com/vllm-project/vllm/pull/54160), [#67659](https://github.com/vllm-project/vllm/pull/67659), [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68770](https://github.com/vllm-project/vllm/pull/68770) |
| `vllm/models/hy_v4/nvidia/mtp.py` | [#54160](https://github.com/vllm-project/vllm/pull/54160), [#68296](https://github.com/vllm-project/vllm/pull/68296) |
| `vllm/models/hy_v4/nvidia/triton_ihc.py` | no retained PR matched this path |
| `vllm/models/hy_v4/vl_stub.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296) |
| `vllm/models/hy_v4/weight_utils.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69013](https://github.com/vllm-project/vllm/pull/69013) |
| `vllm/models/hy_v4_flash/__init__.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4_flash/amd/__init__.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4_flash/amd/attention.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70004](https://github.com/vllm-project/vllm/pull/70004) |
| `vllm/models/hy_v4_flash/amd/compressed_indexer.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4_flash/amd/indexpool_ops.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4_flash/amd/indexpool_prepare.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4_flash/amd/model.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#76153](https://github.com/vllm-project/vllm/pull/76153) |
| `vllm/models/hy_v4_flash/amd/moe.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4_flash/amd/swa.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4_flash/common/__init__.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4_flash/common/engram.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69404](https://github.com/vllm-project/vllm/pull/69404), [#70039](https://github.com/vllm-project/vllm/pull/70039), [#70300](https://github.com/vllm-project/vllm/pull/70300) |
| `vllm/models/hy_v4_flash/common/engram_ops.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70039](https://github.com/vllm-project/vllm/pull/70039) |
| `vllm/models/hy_v4_flash/common/indexpool_cache.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839) |
| `vllm/models/hy_v4_flash/common/model.py` | [#68387](https://github.com/vllm-project/vllm/pull/68387), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69861](https://github.com/vllm-project/vllm/pull/69861), [#70039](https://github.com/vllm-project/vllm/pull/70039), [#70300](https://github.com/vllm-project/vllm/pull/70300), [#76153](https://github.com/vllm-project/vllm/pull/76153), [#77374](https://github.com/vllm-project/vllm/pull/77374) |
| `vllm/models/hy_v4_flash/common/vl_model.py` | [#68839](https://github.com/vllm-project/vllm/pull/68839), [#70300](https://github.com/vllm-project/vllm/pull/70300) |
| `vllm/models/hy_v4_flash/configs.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68661](https://github.com/vllm-project/vllm/pull/68661), [#69013](https://github.com/vllm-project/vllm/pull/69013), [#70300](https://github.com/vllm-project/vllm/pull/70300), [#76153](https://github.com/vllm-project/vllm/pull/76153), [#77505](https://github.com/vllm-project/vllm/pull/77505) |
| `vllm/models/hy_v4_flash/dfly_config.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296), [#71287](https://github.com/vllm-project/vllm/pull/71287), [#77374](https://github.com/vllm-project/vllm/pull/77374) |
| `vllm/models/hy_v4_flash/nvidia/__init__.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296) |
| `vllm/models/hy_v4_flash/nvidia/attention.py` | [#68296](https://github.com/vllm-project/vllm/pull/68296), [#68365](https://github.com/vllm-project/vllm/pull/68365), [#68387](https://github.com/vllm-project/vllm/pull/68387), [#68770](https://github.com/vllm-project/vllm/pull/68770), [#68839](https://github.com/vllm-project/vllm/pull/68839), [#69780](https://github.com/vllm-project/vllm/pull/69780) |
| ... | 12 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 45
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 45
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-08-29 | [#54160](https://github.com/vllm-project/vllm/pull/54160) | merged | [Hy4] support Hy4-preview model | `vllm/tool_parsers/hy_v4_tool_parser.py`, `vllm/models/hy_v4/nvidia/mtp.py`, `vllm/models/hy_v4/nvidia/attention.py` |
| 2026-09-08 | [#54405](https://github.com/vllm-project/vllm/pull/54405) | merged | [ROCm][CI] Enable HY-V4 model initialization on ROCm | `vllm/models/hy_v4/__init__.py` |
| 2026-09-21 | [#57526](https://github.com/vllm-project/vllm/pull/57526) | merged | [Perf][ROCm] Add a ROCm path for Hy4 and compile the backbone | `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4/__init__.py`, `vllm/models/hy_v4/amd/__init__.py` |
| 2026-09-21 | [#57811](https://github.com/vllm-project/vllm/pull/57811) | merged | [BUGFIX][HY4] Record indexer completion event for full CUDA graph capture | `vllm/models/hy_v4/nvidia/attention.py` |
| 2026-10-21 | [#58509](https://github.com/vllm-project/vllm/pull/58509) | merged | [ROCm][Perf] HY4 preview perf boost | `vllm/models/hy_v4/amd/triton_ihc.py`, `vllm/models/hy_v4/amd/hc.py`, `tests/models/hy_v4/test_triton_ihc.py` |
| 2026-11-04 | [#64763](https://github.com/vllm-project/vllm/pull/64763) | merged | [ROCm][HY4] Use breakable graphs without torch.compile | `vllm/models/hy_v4/amd/model.py` |
| 2026-11-16 | [#67490](https://github.com/vllm-project/vllm/pull/67490) | merged | [Perf][Hy4] Enable sink-aware ShardQ prefill | `tests/models/hy_v4/test_shardq_sinks.py`, `vllm/models/hy_v4/nvidia/flashmla_sparse.py`, `vllm/models/hy_v4/nvidia/attention.py` |
| 2026-11-17 | [#67659](https://github.com/vllm-project/vllm/pull/67659) | merged | [Perf][Hy4] Sequence parallelism for iHC | `tests/models/hy_v4/test_sequence_parallel.py`, `vllm/models/hy_v4/nvidia/model.py`, `vllm/models/hy_v4/nvidia/moe.py` |
| 2026-11-18 | [#68295](https://github.com/vllm-project/vllm/pull/68295) | merged | [Recipe] Add HY4 Flash | `recipes/models/tencent/Hy4-flash.yaml` |
| 2026-11-19 | [#68296](https://github.com/vllm-project/vllm/pull/68296) | merged | [Model] Add HY4 Flash and multimodal support | `rust/src/chat/src/multimodal/models/hy_v4_vl.rs`, `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs`, `vllm/transformers_utils/processors/hy_v4.py` |
| 2026-11-20 | [#68844](https://github.com/vllm-project/vllm/pull/68844) | merged | [Recipe] Add HY4 | `recipes/models/tencent/Hy4.yaml` |
| 2026-11-20 | [#68689](https://github.com/vllm-project/vllm/pull/68689) | merged | [Bugfix] Fix hy-v4 mxfp4dfly, data-parallel and cudagraph_mm_encoder, reasoning_parser error | `vllm/reasoning/hy_v4_reasoning_parser.py`, `vllm/models/hy_v4/dfly_config.py` |
| 2026-11-21 | [#69026](https://github.com/vllm-project/vllm/pull/69026) | merged | [HiSparse] Support HY4 Flash | `vllm/models/hy_v4_flash/nvidia/model.py` |
| 2026-11-21 | [#69013](https://github.com/vllm-project/vllm/pull/69013) | merged | [Model] Hy4-flash Cleanup | `vllm/models/hy_v4/nvidia/model.py`, `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4_flash/nvidia/model.py` |
| 2026-11-23 | [#69193](https://github.com/vllm-project/vllm/pull/69193) | merged | [Bugfix] Restore HY4 Flash CUDA platform checks | `vllm/models/hy_v4_flash/nvidia/model.py`, `vllm/models/hy_v4_flash/nvidia/vl_model.py` |
| 2026-11-23 | [#68651](https://github.com/vllm-project/vllm/pull/68651) | merged | [HY4 Flash][Spec Decode] Allow DecodeBenchConnector and synthetic DFly acceptance | `tests/models/hy_v4/test_flash_decode_bench_config.py`, `vllm/models/hy_v4/nvidia/dfly_speculator.py` |
| 2026-11-23 | [#69274](https://github.com/vllm-project/vllm/pull/69274) | merged | [Spec Decode][HY4] Allow DFly on any compressed-tensors target scheme (NVFP4) | `vllm/models/hy_v4/dfly_config.py`, `vllm/models/hy_v4/nvidia/dfly.py` |
| 2026-11-23 | [#68770](https://github.com/vllm-project/vllm/pull/68770) | merged | [Model][PERF] HY4 Flash Improvement | `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py`, `vllm/models/hy_v4/nvidia/flashmla_sparse.py`, `vllm/models/hy_v4_flash/nvidia/compressed_indexer.py` |
| 2026-11-23 | [#69472](https://github.com/vllm-project/vllm/pull/69472) | merged | [Docs] Fix HY4 Flash IndexPool API reference warnings | `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py` |
| 2026-11-24 | [#68661](https://github.com/vllm-project/vllm/pull/68661) | merged | [HY4 Flash][MoE] Allow passthrough all2all backend with DP | `tests/models/hy_v4/test_flash_dp_config.py`, `vllm/models/hy_v4_flash/configs.py` |
| 2026-11-24 | [#69426](https://github.com/vllm-project/vllm/pull/69426) | merged | [EPD] Support metadata-only images and videos for HY4 and HY4 Flash | `tests/models/multimodal/processing/test_hy_v4.py`, `vllm/models/hy_v4/nvidia/mm_preprocess.py`, `vllm/models/hy_v4_flash/nvidia/vl_model.py` |
| 2026-11-24 | [#68839](https://github.com/vllm-project/vllm/pull/68839) | merged | [Model][ROCm] Hy4 and Hy4-Flash enablement and recipe on ROCm | `vllm/models/hy_v4/common/dfly_speculator.py`, `vllm/models/hy_v4/nvidia/dfly_speculator.py`, `tests/models/hy_v4_flash/test_rocm_modules.py` |
| 2026-11-25 | [#69676](https://github.com/vllm-project/vllm/pull/69676) | merged | [Model] Enable data-parallel multimodal encoder for HY4 | `vllm/models/hy_v4/common/vision.py`, `vllm/models/hy_v4/common/vl_model.py` |
| 2026-11-25 | [#68365](https://github.com/vllm-project/vllm/pull/68365) | merged | [HY4 Flash] Allow fp8_ds_mla KV cache on Flash sliding-window MLA | `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py`, `vllm/model_executor/layers/attention/mla_attention.py`, `vllm/models/hy_v4_flash/nvidia/attention.py` |
| 2026-11-26 | [#69780](https://github.com/vllm-project/vllm/pull/69780) | merged | [Model][Perf] HY4: Use the fused iHC boundary op on all paths and fuse HY4 Flash q/kv-a projections | `vllm/models/hy_v4/nvidia/hc.py`, `vllm/models/hy_v4/nvidia/model.py`, `tests/models/hy_v4/test_sequence_parallel.py` |
| 2026-11-26 | [#70004](https://github.com/vllm-project/vllm/pull/70004) | merged | [ROCm][HY4] fp8_ds_mla with sinks, ShardQ and iHC sequence parallelism on ROCm | `tests/models/hy_v4/test_shardq_sinks.py`, `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4/amd/aiter_mla_sparse.py` |
| 2026-11-27 | [#69573](https://github.com/vllm-project/vllm/pull/69573) | merged | [Bugfix][Model] Hy4 VL: emit encoder graph axis keys only with video | `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py`, `tests/models/hy_v4_flash/test_rocm_modules.py`, `vllm/models/hy_v4/common/vl_cudagraph.py` |
| 2026-11-27 | [#69404](https://github.com/vllm-project/vllm/pull/69404) | merged | [Bugfix] Hy4-flash Engram: hash padded-vocab ids as pad, reject microbatching | `vllm/models/hy_v4_flash/common/engram.py`, `tests/kernels/test_hy_v4_flash_kernels.py` |
| 2026-11-27 | [#70305](https://github.com/vllm-project/vllm/pull/70305) | merged | [ROCm][CI] Fix HY4 sequence parallel test on the ROCm decoder layer | `tests/models/hy_v4/test_sequence_parallel.py` |
| 2026-11-27 | [#70300](https://github.com/vllm-project/vllm/pull/70300) | merged | [Model] HY4 Flash: support pipeline parallelism and DFly with PD disaggregation | `vllm/models/hy_v4_flash/nvidia/model.py`, `tests/models/hy_v4/test_flash_decode_bench_config.py`, `vllm/models/hy_v4_flash/common/model.py` |
| 2026-12-03 | [#71212](https://github.com/vllm-project/vllm/pull/71212) | merged | [Spec Decode] Give HY-V4 DFly draft layers a construction-time writable KV alias | `vllm/models/hy_v4/common/dfly_target_reuse.py`, `vllm/model_executor/layers/attention/mla_attention.py`, `vllm/models/hy_v4/amd/dfly.py` |
| 2026-12-05 | [#71287](https://github.com/vllm-project/vllm/pull/71287) | merged | [Spec Decode] Enable adaptive verification for HY4 Flash DFly | `vllm/models/hy_v4/common/dfly_speculator.py`, `vllm/models/hy_v4_flash/nvidia/swa.py`, `vllm/models/hy_v4_flash/dfly_config.py` |
| 2026-12-05 | [#71822](https://github.com/vllm-project/vllm/pull/71822) | merged | [Recipe] Add HY4 MXFP4 deployment recipe | `recipes/models/tencent/Hy4.yaml` |
| 2026-12-05 | [#68387](https://github.com/vllm-project/vllm/pull/68387) | merged | [HY4 Flash] Capability 12 (DGX Spark) attention and ModelOpt NVFP4 experts | `tests/models/hy_v4_flash/test_sm120_sink_gpu.py`, `vllm/models/hy_v4_flash/nvidia/sm120.py`, `tests/models/hy_v4_flash/test_sm120_sink.py` |
| 2026-12-05 | [#70926](https://github.com/vllm-project/vllm/pull/70926) | merged | [Bugfix][Hy4] Fix out-of-bounds M-RoPE read while capturing breakable CUDA graphs | `tests/models/hy_v4/test_hy_v4_mrope.py`, `vllm/models/hy_v4/common/mrope.py` |
| 2026-12-09 | [#69861](https://github.com/vllm-project/vllm/pull/69861) | merged | [Model][HY4 Flash] Load compressed-tensors W4A16 expert shape metadata | `vllm/models/hy_v4_flash/common/model.py` |
| 2026-12-11 | [#71603](https://github.com/vllm-project/vllm/pull/71603) | merged | [Bugfix][Hy4] Fix PP buffer slicing for M-RoPE positions | `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4/nvidia/model.py` |
| 2026-12-11 | [#70039](https://github.com/vllm-project/vllm/pull/70039) | merged | [Perf][HY4 Flash] Support asynchronous prefetch for Engram lookups | `vllm/models/hy_v4_flash/common/engram.py`, `vllm/models/hy_v4_flash/common/model.py`, `vllm/models/hy_v4_flash/common/engram_ops.py` |
| 2026-12-12 | [#71530](https://github.com/vllm-project/vllm/pull/71530) | merged | [HiSparse][HY4 Flash] Fix fp8_ds_mla KV cache with HiSparse | `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py`, `vllm/models/hy_v4_flash/nvidia/swa.py` |
| 2026-12-21 | [#76153](https://github.com/vllm-project/vllm/pull/76153) | merged | [HY4 Flash][EPLB] Support expert load balancing for HY4 Flash | `vllm/models/hy_v4_flash/common/model.py`, `vllm/models/hy_v4_flash/nvidia/model.py`, `vllm/models/hy_v4_flash/configs.py` |
| 2026-12-24 | [#77117](https://github.com/vllm-project/vllm/pull/77117) | merged | [Spec Decode][HY4] Enable adaptive verification for HY4 DFly | `vllm/models/hy_v4/nvidia/flashmla_sparse.py`, `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py`, `vllm/models/hy_v4/dfly_config.py` |
| 2026-12-24 | [#77372](https://github.com/vllm-project/vllm/pull/77372) | merged | [Recipe] Add HY4.1 Flash | `recipes/models/tencent/Hy4.1-flash.yaml` |
| 2026-12-24 | [#77374](https://github.com/vllm-project/vllm/pull/77374) | merged | [Model] Support HY4.1 Flash | `vllm/models/hy_v4/nvidia/dfly.py`, `vllm/models/hy_v4/amd/dfly.py`, `vllm/models/hy_v4/common/dfly_speculator.py` |
| 2026-12-24 | [#77419](https://github.com/vllm-project/vllm/pull/77419) | merged | [EPLB][HY4] Enable EPLB for HY4 | `vllm/models/hy_v4/nvidia/model.py`, `vllm/models/hy_v4/amd/model.py` |
| 2026-12-25 | [#77505](https://github.com/vllm-project/vllm/pull/77505) | merged | [HY4/Flash][Elastic EP] Support Elastic EP for HY4 & HY4 Flash | `vllm/models/hy_v4_flash/configs.py`, `vllm/models/hy_v4_flash/nvidia/model.py`, `vllm/models/hy_v4/nvidia/model.py` |

## Per-PR Diff Audit Cards

### PR #54160 - [Hy4] support Hy4-preview model

- Link: https://github.com/vllm-project/vllm/pull/54160
- Status/date: merged / 2026-08-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/__init__.py`, `vllm/models/hy_v4/nvidia/__init__.py`, `vllm/models/hy_v4/nvidia/attention.py`, `vllm/models/hy_v4/nvidia/flashmla_sparse.py`, `vllm/models/hy_v4/nvidia/hc.py` and 11 files; associated commits `b2f685834a64`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 47 files, +6260/-217, 7355 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tool_parsers/hy_v4_tool_parser.py` added +1166/-0 (1166 lines); hunks: -0,0 +1,1166; symbols: ToolSchema, ToolCallDict, ExtractResult, StreamToolCall, touching `ToolSchema, ToolCallDict, ExtractResult`; `vllm/models/hy_v4/nvidia/mtp.py` added +937/-0 (937 lines); hunks: -0,0 +1,937; symbols: _get_spec_layer_idx_from_weight_name, _should_skip_missing_mtp_scale_param, _resolve_fused_expert_param, _prepare_mtp_fp8_expert_scale, touching `_get_spec_layer_idx_from_weight_name, _should_skip_missing_mtp_scale_param, _resolve_fused_expert_param`; `vllm/models/hy_v4/nvidia/attention.py` added +765/-0 (765 lines); hunks: -0,0 +1,765; symbols: compute_skip_topk_layers, is_skip_topk_indexer_weight, Indexer, __init__, touching `compute_skip_topk_layers, is_skip_topk_indexer_weight, Indexer`; `vllm/models/hy_v4/nvidia/model.py` added +716/-0 (716 lines); hunks: -0,0 +1,716; symbols: _normalize_hyv4_config, HYV4DecoderLayer, __init__, forward, touching `_normalize_hyv4_config, HYV4DecoderLayer, __init__`.
- Code diff details:
  - `vllm/tool_parsers/hy_v4_tool_parser.py` added +1166/-0 (1166 lines); hunks: -0,0 +1,1166; symbols: ToolSchema, ToolCallDict, ExtractResult, StreamToolCall
  - `vllm/models/hy_v4/nvidia/mtp.py` added +937/-0 (937 lines); hunks: -0,0 +1,937; symbols: _get_spec_layer_idx_from_weight_name, _should_skip_missing_mtp_scale_param, _resolve_fused_expert_param, _prepare_mtp_fp8_expert_scale
  - `vllm/models/hy_v4/nvidia/attention.py` added +765/-0 (765 lines); hunks: -0,0 +1,765; symbols: compute_skip_topk_layers, is_skip_topk_indexer_weight, Indexer, __init__
  - `vllm/models/hy_v4/nvidia/model.py` added +716/-0 (716 lines); hunks: -0,0 +1,716; symbols: _normalize_hyv4_config, HYV4DecoderLayer, __init__, forward
  - `vllm/models/hy_v4/nvidia/hc.py` added +370/-0 (370 lines); hunks: -0,0 +1,370; symbols: HYV4HCPreLayer, __init__, reset_parameters, forward
- Key code excerpts:

```diff
diff -- vllm/tool_parsers/hy_v4_tool_parser.py
@@ -0,0 +1,1166 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from __future__ import annotations
+import ast
+import json
+from typing import Any, TypedDict
diff -- vllm/models/hy_v4/nvidia/mtp.py
@@ -0,0 +1,937 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Multi-token prediction (MTP) head for HY V4 (NVIDIA)."""
+import copy
+import typing
+from collections.abc import Callable, Iterable
diff -- vllm/models/hy_v4/nvidia/attention.py
@@ -0,0 +1,765 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tool_parsers/hy_v4_tool_parser.py` added +1166/-0; `vllm/models/hy_v4/nvidia/mtp.py` added +937/-0; `vllm/models/hy_v4/nvidia/attention.py` added +765/-0; `vllm/models/hy_v4/nvidia/model.py` added +716/-0; `vllm/models/hy_v4/nvidia/hc.py` added +370/-0; `vllm/reasoning/hy_v4_reasoning_parser.py` added +324/-0
- Risk and verification: The diff ships test coverage in `tests/models/registry.py`, `tests/models/test_registry.py`, `tests/models/utils.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54405 - [ROCm][CI] Enable HY-V4 model initialization on ROCm

- Link: https://github.com/vllm-project/vllm/pull/54405
- Status/date: merged / 2026-09-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/__init__.py`; associated commits `6b5a12c0f843`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +6/-7, 36 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/__init__.py` modified +4/-5 (9 lines); hunks: -14,19 +14,18.
- Code diff details:
  - `vllm/models/hy_v4/__init__.py` modified +4/-5 (9 lines); hunks: -14,19 +14,18
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/__init__.py
@@ -14,19 +14,18 @@
-Only NVIDIA is supported for now. The port also drops the reference
+NVIDIA and ROCm are supported. The port also drops the reference
-if current_platform.is_rocm():
-    raise NotImplementedError("hy_v4 does not yet support ROCm.")
-elif current_platform.is_xpu():
+if current_platform.is_xpu():
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/__init__.py` modified +4/-5
- Risk and verification: The diff ships test coverage in `tests/models/test_registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57526 - [Perf][ROCm] Add a ROCm path for Hy4 and compile the backbone

- Link: https://github.com/vllm-project/vllm/pull/57526
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/__init__.py`, `vllm/models/hy_v4/amd/__init__.py`, `vllm/models/hy_v4/amd/model.py`; associated commits `0ff0477ff955`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +782/-7, 816 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/amd/model.py` added +718/-0 (718 lines); hunks: -0,0 +1,718; symbols: _normalize_hyv4_config, HYV4DecoderLayer, __init__, forward, touching `_normalize_hyv4_config, HYV4DecoderLayer, __init__`; `vllm/models/hy_v4/__init__.py` modified +14/-7 (21 lines); hunks: -14,20 +14,27; `vllm/models/hy_v4/amd/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2.
- Code diff details:
  - `vllm/models/hy_v4/amd/model.py` added +718/-0 (718 lines); hunks: -0,0 +1,718; symbols: _normalize_hyv4_config, HYV4DecoderLayer, __init__, forward
  - `vllm/models/hy_v4/__init__.py` modified +14/-7 (21 lines); hunks: -14,20 +14,27
  - `vllm/models/hy_v4/amd/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/amd/model.py
@@ -0,0 +1,718 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Adapted from
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
diff -- vllm/models/hy_v4/__init__.py
@@ -14,20 +14,27 @@
-NVIDIA and ROCm are supported. The port also drops the reference
-implementation's HPC/TPCP fusion paths, which depend on infrastructure that
-does not exist in this tree.
+NVIDIA and ROCm are supported, the latter through `amd/`. The port also drops
+the reference implementation's HPC/TPCP fusion paths, which depend on
+infrastructure that does not exist in this tree.
diff -- vllm/models/hy_v4/amd/__init__.py
@@ -0,0 +1,2 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/amd/model.py` added +718/-0; `vllm/models/hy_v4/__init__.py` modified +14/-7; `vllm/models/hy_v4/amd/__init__.py` added +2/-0
- Risk and verification: The diff ships test coverage in `tests/models/test_hyv4_rocm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57811 - [BUGFIX][HY4] Record indexer completion event for full CUDA graph capture

- Link: https://github.com/vllm-project/vllm/pull/57811
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/nvidia/attention.py`; associated commits `86ce4d10e290`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-0, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/nvidia/attention.py` modified +2/-0 (2 lines); hunks: -758,6 +758,8 @@ def _indexer_and_attn(; symbols: _indexer_and_attn, touching `_indexer_and_attn`.
- Code diff details:
  - `vllm/models/hy_v4/nvidia/attention.py` modified +2/-0 (2 lines); hunks: -758,6 +758,8 @@ def _indexer_and_attn(; symbols: _indexer_and_attn
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/nvidia/attention.py
@@ -758,6 +758,8 @@ def _indexer_and_attn(
+        if self.is_sparse:
+            self.mla_attn.impl.record_logical_topk_ready()  # type: ignore[attr-defined]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/nvidia/attention.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4/nvidia/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58509 - [ROCm][Perf] HY4 preview perf boost

- Link: https://github.com/vllm-project/vllm/pull/58509
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `benchmarks/kernels/benchmark_hy_v4_ihc.py`, `tests/models/hy_v4/test_triton_ihc.py`, `vllm/models/hy_v4/amd/hc.py`, `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4/amd/triton_ihc.py`; associated commits `833349105b95`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +1511/-59, 1794 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/amd/triton_ihc.py` added +550/-0 (550 lines); hunks: -0,0 +1,550; symbols: triton_ihc_supported, _ihc_pre_stage1, _ihc_pre_stage2, _ihc_post_kernel, touching `triton_ihc_supported, _ihc_pre_stage1, _ihc_pre_stage2`; `vllm/models/hy_v4/amd/hc.py` added +390/-0 (390 lines); hunks: -0,0 +1,390; symbols: HYV4HCPreLayer, __init__, reset_parameters, forward, touching `HYV4HCPreLayer, __init__, reset_parameters`; `tests/models/hy_v4/test_triton_ihc.py` added +239/-0 (239 lines); hunks: -0,0 +1,239; symbols: _reset_random_seed, _pre_reference, _rms_norm_reference, _post_pre_rms_norm_reference, touching `_reset_random_seed, _pre_reference, _rms_norm_reference`; `vllm/models/hy_v4/amd/model.py` modified +44/-7 (51 lines); hunks: -67,8 +67,13; -192,15 +197,35 @@ def _forward_ihc(; symbols: _forward_ihc, _is_fused_expert_weight, process_weights_after_loading, HYV4ForCausalLM, touching `_forward_ihc, _is_fused_expert_weight, process_weights_after_loading`.
- Code diff details:
  - `vllm/models/hy_v4/amd/triton_ihc.py` added +550/-0 (550 lines); hunks: -0,0 +1,550; symbols: triton_ihc_supported, _ihc_pre_stage1, _ihc_pre_stage2, _ihc_post_kernel
  - `vllm/models/hy_v4/amd/hc.py` added +390/-0 (390 lines); hunks: -0,0 +1,390; symbols: HYV4HCPreLayer, __init__, reset_parameters, forward
  - `tests/models/hy_v4/test_triton_ihc.py` added +239/-0 (239 lines); hunks: -0,0 +1,239; symbols: _reset_random_seed, _pre_reference, _rms_norm_reference, _post_pre_rms_norm_reference
  - `vllm/models/hy_v4/amd/model.py` modified +44/-7 (51 lines); hunks: -67,8 +67,13; -192,15 +197,35 @@ def _forward_ihc(; symbols: _forward_ihc, _is_fused_expert_weight, process_weights_after_loading, HYV4ForCausalLM
  - `benchmarks/kernels/benchmark_hy_v4_ihc.py` modified +191/-32 (223 lines); hunks: -1,24 +1,33; -51,22 +60,90 @@ def eager_post(; symbols: eager_pre, eager_post, eager_post_pre_rms_norm, _timer
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/amd/triton_ihc.py
@@ -0,0 +1,550 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""ROCm Triton iHC kernels for HY V4.
+This module is intentionally separate from the CUDA implementation.  The
+kernels use fp32 reductions and fixed launch shapes that are suitable for
+HIP/Triton graph capture.
diff -- vllm/models/hy_v4/amd/hc.py
@@ -0,0 +1,390 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""iHC (independent Hyper-Connections) layers for HY V4 (ROCm).
+iHC replaces the single residual stream of a standard transformer with
+``hc_mult`` parallel residual channels. Each decoder sub-block reduces the
+channels to one hidden state (``HYV4HCPreLayer``), runs the sub-block, then
diff -- tests/models/hy_v4/test_triton_ihc.py
@@ -0,0 +1,239 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/amd/triton_ihc.py` added +550/-0; `vllm/models/hy_v4/amd/hc.py` added +390/-0; `vllm/models/hy_v4/amd/model.py` modified +44/-7
  - tests: `tests/models/hy_v4/test_triton_ihc.py` added +239/-0
  - other: `benchmarks/kernels/benchmark_hy_v4_ihc.py` modified +191/-32
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_triton_ihc.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64763 - [ROCm][HY4] Use breakable graphs without torch.compile

- Link: https://github.com/vllm-project/vllm/pull/64763
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/amd/model.py`; associated commits `e5d9bad98e59`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +51/-18, 135 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/amd/model.py` modified +0/-2 (2 lines); hunks: -32,7 +32,6; -236,7 +235,6 @@ def _forward_ihc(; symbols: _forward_ihc, HYV4Model, touching `_forward_ihc, HYV4Model`.
- Code diff details:
  - `vllm/models/hy_v4/amd/model.py` modified +0/-2 (2 lines); hunks: -32,7 +32,6; -236,7 +235,6 @@ def _forward_ihc(; symbols: _forward_ihc, HYV4Model
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/amd/model.py
@@ -32,7 +32,6 @@
-from vllm.compilation.decorators import support_torch_compile
@@ -236,7 +235,6 @@ def _forward_ihc(
-@support_torch_compile
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/amd/model.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4/amd/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67490 - [Perf][Hy4] Enable sink-aware ShardQ prefill

- Link: https://github.com/vllm-project/vllm/pull/67490
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_shardq_sinks.py`, `vllm/models/hy_v4/nvidia/attention.py`, `vllm/models/hy_v4/nvidia/flashmla_sparse.py`; associated commits `81e20e92e880`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +178/-32, 283 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_shardq_sinks.py` added +138/-0 (138 lines); hunks: -0,0 +1,138; symbols: _check_sinks, test_local_and_shardq_sinks_follow_checkpoint_reload, touching `_check_sinks, test_local_and_shardq_sinks_follow_checkpoint_reload`; `vllm/models/hy_v4/nvidia/flashmla_sparse.py` modified +30/-11 (41 lines); hunks: -16,8 +16,8; -52,9 +52,8 @@ class HYV4FlashMLASparseImpl(FlashMLASparseImpl):; symbols: HYV4FlashMLASparseImpl, __init__, _validate_sinks, touching `HYV4FlashMLASparseImpl, __init__, _validate_sinks`; `vllm/models/hy_v4/nvidia/attention.py` modified +1/-0 (1 lines); hunks: -466,6 +466,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/hy_v4/test_shardq_sinks.py` added +138/-0 (138 lines); hunks: -0,0 +1,138; symbols: _check_sinks, test_local_and_shardq_sinks_follow_checkpoint_reload
  - `vllm/models/hy_v4/nvidia/flashmla_sparse.py` modified +30/-11 (41 lines); hunks: -16,8 +16,8; -52,9 +52,8 @@ class HYV4FlashMLASparseImpl(FlashMLASparseImpl):; symbols: HYV4FlashMLASparseImpl, __init__, _validate_sinks
  - `vllm/models/hy_v4/nvidia/attention.py` modified +1/-0 (1 lines); hunks: -466,6 +466,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_shardq_sinks.py
@@ -0,0 +1,138 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+import torch
+import torch.multiprocessing as mp
+from vllm.config import (
diff -- vllm/models/hy_v4/nvidia/flashmla_sparse.py
@@ -16,8 +16,8 @@
-name would silently change KV cache behaviour. Only`supports_sink` and the
-two kernel wrappers differ from the parent.
+name would silently change KV cache behaviour. This subclass also supplies
+full-head sinks for ShardQ prefill.
@@ -52,9 +52,8 @@ class HYV4FlashMLASparseImpl(FlashMLASparseImpl):
-    # The sinks are sharded by head with TP, and ShardQ runs every head on
diff -- vllm/models/hy_v4/nvidia/attention.py
@@ -466,6 +466,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_shardq_sinks.py` added +138/-0
  - runtime: `vllm/models/hy_v4/nvidia/flashmla_sparse.py` modified +30/-11; `vllm/models/hy_v4/nvidia/attention.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_shardq_sinks.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67659 - [Perf][Hy4] Sequence parallelism for iHC

- Link: https://github.com/vllm-project/vllm/pull/67659
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_sequence_parallel.py`, `vllm/models/hy_v4/nvidia/attention.py`, `vllm/models/hy_v4/nvidia/model.py`, `vllm/models/hy_v4/nvidia/moe.py`; associated commits `5a7fcd38f99e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +217/-2, 377 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_sequence_parallel.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: _keep_ihc_rows_replicated, _check_ihc_rows, begin_layer, check_rows, touching `_keep_ihc_rows_replicated, _check_ihc_rows, begin_layer`; `vllm/models/hy_v4/nvidia/model.py` modified +64/-2 (66 lines); hunks: -32,9 +32,11; -59,6 +61,12; symbols: _normalize_hyv4_config, __init__, _forward_ihc, touching `_normalize_hyv4_config, __init__, _forward_ihc`; `vllm/models/hy_v4/nvidia/moe.py` modified +3/-0 (3 lines); hunks: -91,6 +91,7 @@ def __init__(; -167,7 +168,9 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/hy_v4/nvidia/attention.py` modified +2/-0 (2 lines); hunks: -254,6 +254,7 @@ def __init__(; -368,6 +369,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/hy_v4/test_sequence_parallel.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: _keep_ihc_rows_replicated, _check_ihc_rows, begin_layer, check_rows
  - `vllm/models/hy_v4/nvidia/model.py` modified +64/-2 (66 lines); hunks: -32,9 +32,11; -59,6 +61,12; symbols: _normalize_hyv4_config, __init__, _forward_ihc
  - `vllm/models/hy_v4/nvidia/moe.py` modified +3/-0 (3 lines); hunks: -91,6 +91,7 @@ def __init__(; -167,7 +168,9 @@ def __init__(; symbols: __init__
  - `vllm/models/hy_v4/nvidia/attention.py` modified +2/-0 (2 lines); hunks: -254,6 +254,7 @@ def __init__(; -368,6 +369,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_sequence_parallel.py
@@ -0,0 +1,144 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from functools import partial
+import pytest
+from tests.models.utils import check_logprobs_close
+from vllm import SamplingParams
diff -- vllm/models/hy_v4/nvidia/model.py
@@ -32,9 +32,11 @@
+import vllm.envs as envs
+    tensor_model_parallel_all_reduce,
@@ -59,6 +61,12 @@
+from vllm.models.common.ops.sequence_parallel import (
+    is_sequence_parallel_active,
+    sp_all_gather,
diff -- vllm/models/hy_v4/nvidia/moe.py
@@ -91,6 +91,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_sequence_parallel.py` added +144/-0
  - runtime: `vllm/models/hy_v4/nvidia/model.py` modified +64/-2; `vllm/models/hy_v4/nvidia/moe.py` modified +3/-0; `vllm/models/hy_v4/nvidia/attention.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_sequence_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68295 - [Recipe] Add HY4 Flash

- Link: https://github.com/vllm-project/vllm/pull/68295
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/tencent/Hy4-flash.yaml`; associated commits `51d9b9ab07f1`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +161/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/tencent/Hy4-flash.yaml` added +161/-0 (161 lines).
- Code diff details:
  - `recipes/models/tencent/Hy4-flash.yaml` added +161/-0 (161 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/tencent/Hy4-flash.yaml` added +161/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/tencent/Hy4-flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #68296 - [Model] Add HY4 Flash and multimodal support

- Link: https://github.com/vllm-project/vllm/pull/68296
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/multimodal/models/hy_v4_vl.rs`, `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs`, `rust/src/chat/src/multimodal/models/hy_v4_vl/sampling.rs`, `vllm/models/hy_v4/__init__.py`, `vllm/models/hy_v4/dfly_config.py` and 28 files; associated commits `b067b6f6fa50`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 82 files, +12257/-369, 13853 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/src/multimodal/models/hy_v4_vl.rs` added +1544/-0 (1544 lines); hunks: -0,0 +1,1544; symbols: default, defaults, touching `default, defaults`; `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs` added +1120/-0 (1120 lines); hunks: -0,0 +1,1120; symbols: defaults, carries, touching `defaults, carries`; `vllm/transformers_utils/processors/hy_v4.py` added +684/-0 (684 lines); hunks: -0,0 +1,684; symbols: smart_resize, patchify, HYV4ImageProcessorKwargs, HYV4VLImageProcessor, touching `smart_resize, patchify, HYV4ImageProcessorKwargs`; `vllm/models/hy_v4/nvidia/dfly_speculator.py` added +587/-0 (587 lines); hunks: -0,0 +1,587; symbols: DFlyProposeInputs, HYV4DFlyQueryModel, __init__, forward, touching `DFlyProposeInputs, HYV4DFlyQueryModel, __init__`.
- Code diff details:
  - `rust/src/chat/src/multimodal/models/hy_v4_vl.rs` added +1544/-0 (1544 lines); hunks: -0,0 +1,1544; symbols: default, defaults
  - `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs` added +1120/-0 (1120 lines); hunks: -0,0 +1,1120; symbols: defaults, carries
  - `vllm/transformers_utils/processors/hy_v4.py` added +684/-0 (684 lines); hunks: -0,0 +1,684; symbols: smart_resize, patchify, HYV4ImageProcessorKwargs, HYV4VLImageProcessor
  - `vllm/models/hy_v4/nvidia/dfly_speculator.py` added +587/-0 (587 lines); hunks: -0,0 +1,587; symbols: DFlyProposeInputs, HYV4DFlyQueryModel, __init__, forward
  - `vllm/models/hy_v4/nvidia/dfly.py` added +492/-0 (492 lines); hunks: -0,0 +1,492; symbols: HYV4DFlyQuantizationConfig, for_model, get_scheme_dict, HYV4DFlyFusion
- Key code excerpts:

```diff
diff -- rust/src/chat/src/multimodal/models/hy_v4_vl.rs
@@ -0,0 +1,1544 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+//! HY4-VL (HunYuan HYV4 VL) vision model contract: image and video lanes.
+//!
+//! Mirrors vLLM's `transformers_utils/processors/hy_v4.py` (`HYV4VLProcessor`)
+//! prompt expansion and `models/hy_v4/nvidia/mm_preprocess.py`
diff -- rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs
@@ -0,0 +1,1120 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+//! HY4-VL vision preprocessors (image + video).
+//!
+//! Port of vLLM's `transformers_utils/processors/hy_v4.py`:
+//!
diff -- vllm/transformers_utils/processors/hy_v4.py
@@ -0,0 +1,684 @@
```

- Extracted files (not manually reviewed):
  - runtime: `rust/src/chat/src/multimodal/models/hy_v4_vl.rs` added +1544/-0; `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs` added +1120/-0; `vllm/transformers_utils/processors/hy_v4.py` added +684/-0; `vllm/models/hy_v4/nvidia/dfly_speculator.py` added +587/-0; `vllm/models/hy_v4/nvidia/dfly.py` added +492/-0; `vllm/models/hy_v4_flash/nvidia/model.py` added +472/-0
- Risk and verification: Runtime changes concentrate in `rust/src/chat/src/multimodal/models/hy_v4_vl.rs`, `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs`, `vllm/transformers_utils/processors/hy_v4.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68844 - [Recipe] Add HY4

- Link: https://github.com/vllm-project/vllm/pull/68844
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/tencent/Hy4.yaml`; associated commits `700af4612915`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +207/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/tencent/Hy4.yaml` added +207/-0 (207 lines).
- Code diff details:
  - `recipes/models/tencent/Hy4.yaml` added +207/-0 (207 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/tencent/Hy4.yaml` added +207/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/tencent/Hy4.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #68689 - [Bugfix] Fix hy-v4 mxfp4dfly, data-parallel and cudagraph_mm_encoder, reasoning_parser error

- Link: https://github.com/vllm-project/vllm/pull/68689
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/dfly_config.py`, `vllm/reasoning/hy_v4_reasoning_parser.py`; associated commits `8e45c458f619`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +99/-99, 374 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/reasoning/hy_v4_reasoning_parser.py` modified +76/-44 (120 lines); hunks: -96,6 +96,11 @@ def __init__(self, vocab: dict[str, int], token_suffix: str,...; -183,57 +188,48 @@ def extract_reasoning_streaming(; symbols: __init__, has_reasoning_ended, extract_reasoning_streaming, finish_streaming, touching `__init__, has_reasoning_ended, extract_reasoning_streaming`; `vllm/models/hy_v4/dfly_config.py` modified +0/-1 (1 lines); hunks: -200,7 +200,6 @@ def target_rope_parameters(cls, target_text_config, draft_co...; symbols: target_rope_parameters, verify_target_parallel_config, touching `target_rope_parameters, verify_target_parallel_config`.
- Code diff details:
  - `vllm/reasoning/hy_v4_reasoning_parser.py` modified +76/-44 (120 lines); hunks: -96,6 +96,11 @@ def __init__(self, vocab: dict[str, int], token_suffix: str,...; -183,57 +188,48 @@ def extract_reasoning_streaming(; symbols: __init__, has_reasoning_ended, extract_reasoning_streaming, finish_streaming
  - `vllm/models/hy_v4/dfly_config.py` modified +0/-1 (1 lines); hunks: -200,7 +200,6 @@ def target_rope_parameters(cls, target_text_config, draft_co...; symbols: target_rope_parameters, verify_target_parallel_config
- Key code excerpts:

```diff
diff -- vllm/reasoning/hy_v4_reasoning_parser.py
@@ -96,6 +96,11 @@ def __init__(self, vocab: dict[str, int], token_suffix: str, thinking: bool = Tr
+        self.streaming_reasoning_ended = not thinking
+        self._streaming_buffer = ""
+        self._streaming_tokens = re.compile(
+            f"{re.escape(self.start_token)}|{re.escape(self.end_token)}"
+        )
@@ -183,57 +188,48 @@ def extract_reasoning_streaming(
diff -- vllm/models/hy_v4/dfly_config.py
@@ -200,7 +200,6 @@ def target_rope_parameters(cls, target_text_config, draft_config):
-            "data_parallel_size",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/reasoning/hy_v4_reasoning_parser.py` modified +76/-44; `vllm/models/hy_v4/dfly_config.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/reasoning/hy_v4_reasoning_parser.py`, `vllm/models/hy_v4/dfly_config.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69026 - [HiSparse] Support HY4 Flash

- Link: https://github.com/vllm-project/vllm/pull/69026
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4_flash/nvidia/model.py`; associated commits `bf4a317ee65d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +42/-6, 69 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4_flash/nvidia/model.py` modified +5/-5 (10 lines); hunks: -40,11 +40,11 @@ def validate_runtime(vllm_config: VllmConfig) -> None:; symbols: validate_runtime, touching `validate_runtime`.
- Code diff details:
  - `vllm/models/hy_v4_flash/nvidia/model.py` modified +5/-5 (10 lines); hunks: -40,11 +40,11 @@ def validate_runtime(vllm_config: VllmConfig) -> None:; symbols: validate_runtime
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4_flash/nvidia/model.py
@@ -40,11 +40,11 @@ def validate_runtime(vllm_config: VllmConfig) -> None:
-    if (
-        vllm_config.kv_transfer_config is not None
-        or vllm_config.lora_config is not None
-    ):
-        raise ValueError("HYV4 Flash does not support KV transfer or LoRA")
+    if vllm_config.lora_config is not None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4_flash/nvidia/model.py` modified +5/-5
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4_flash/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69013 - [Model] Hy4-flash Cleanup

- Link: https://github.com/vllm-project/vllm/pull/69013
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4/nvidia/model.py`, `vllm/models/hy_v4/weight_utils.py`, `vllm/models/hy_v4_flash/configs.py`, `vllm/models/hy_v4_flash/nvidia/model.py`; associated commits `1bdc437402d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +242/-435, 934 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/nvidia/model.py` modified +72/-154 (226 lines); hunks: -27,7 +27,6; -69,6 +68,7; symbols: load_fused_expert_weights, load_weights, _should_skip_missing_param, _is_split_expert_weight, touching `load_fused_expert_weights, load_weights, _should_skip_missing_param`; `vllm/models/hy_v4/amd/model.py` modified +62/-154 (216 lines); hunks: -27,7 +27,6; -59,6 +58,7; symbols: load_fused_expert_weights, load_weights, _should_skip_missing_param, _is_split_expert_weight, touching `load_fused_expert_weights, load_weights, _should_skip_missing_param`; `vllm/models/hy_v4_flash/nvidia/model.py` modified +32/-109 (141 lines); hunks: -12,6 +12,7; -20,70 +21,19; symbols: validate_runtime, HYV4FlashDecoderLayer, __init__, _record_part, touching `validate_runtime, HYV4FlashDecoderLayer, __init__`; `vllm/models/hy_v4/weight_utils.py` added +25/-0 (25 lines); hunks: -0,0 +1,25.
- Code diff details:
  - `vllm/models/hy_v4/nvidia/model.py` modified +72/-154 (226 lines); hunks: -27,7 +27,6; -69,6 +68,7; symbols: load_fused_expert_weights, load_weights, _should_skip_missing_param, _is_split_expert_weight
  - `vllm/models/hy_v4/amd/model.py` modified +62/-154 (216 lines); hunks: -27,7 +27,6; -59,6 +58,7; symbols: load_fused_expert_weights, load_weights, _should_skip_missing_param, _is_split_expert_weight
  - `vllm/models/hy_v4_flash/nvidia/model.py` modified +32/-109 (141 lines); hunks: -12,6 +12,7; -20,70 +21,19; symbols: validate_runtime, HYV4FlashDecoderLayer, __init__, _record_part
  - `vllm/models/hy_v4/weight_utils.py` added +25/-0 (25 lines); hunks: -0,0 +1,25
  - `vllm/models/hy_v4_flash/configs.py` modified +4/-0 (4 lines); hunks: -213,11 +213,15 @@ def validate_flash_config(self) -> None:; symbols: validate_flash_config
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/nvidia/model.py
@@ -27,7 +27,6 @@
-import regex as re
@@ -69,6 +68,7 @@
+from vllm.models.hy_v4.weight_utils import HYV4_MLP_MAPPER, HYV4_WEIGHTS_MAPPER
@@ -512,175 +512,97 @@ def load_fused_expert_weights(
-        # Must not be cached on `self`: `process_weights_after_loading` swaps in
-        # kernel-specific expert weights via `replace_parameter`, and a cache
diff -- vllm/models/hy_v4/amd/model.py
@@ -27,7 +27,6 @@
-import regex as re
@@ -59,6 +58,7 @@
+from vllm.models.hy_v4.weight_utils import HYV4_MLP_MAPPER, HYV4_WEIGHTS_MAPPER
@@ -71,7 +71,6 @@
-    HYV4HCPreLayer,
@@ -453,188 +452,97 @@ def load_fused_expert_weights(
diff -- vllm/models/hy_v4_flash/nvidia/model.py
@@ -12,6 +12,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/nvidia/model.py` modified +72/-154; `vllm/models/hy_v4/amd/model.py` modified +62/-154; `vllm/models/hy_v4_flash/nvidia/model.py` modified +32/-109; `vllm/models/hy_v4/weight_utils.py` added +25/-0; `vllm/models/hy_v4_flash/configs.py` modified +4/-0; `vllm/models/hy_v4_flash/nvidia/vl_model.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4/nvidia/model.py`, `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4_flash/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69193 - [Bugfix] Restore HY4 Flash CUDA platform checks

- Link: https://github.com/vllm-project/vllm/pull/69193
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4_flash/nvidia/model.py`; associated commits `83710f05617e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +9/-1, 45 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4_flash/nvidia/model.py` modified +7/-0 (7 lines); hunks: -23,6 +23,7; -34,6 +35,11; symbols: validate_platform, HYV4FlashDecoderLayer, __init__, HYV4FlashForCausalLM, touching `validate_platform, HYV4FlashDecoderLayer, __init__`; `vllm/models/hy_v4_flash/nvidia/vl_model.py` modified +2/-1 (3 lines); hunks: -19,7 +19,7; -73,6 +73,7 @@ class HYV4FlashVLForConditionalGeneration(HYV4VLForConditional...; symbols: HYV4FlashVLProcessingInfo, HYV4FlashVLForConditionalGeneration, __init__, touching `HYV4FlashVLProcessingInfo, HYV4FlashVLForConditionalGeneration, __init__`.
- Code diff details:
  - `vllm/models/hy_v4_flash/nvidia/model.py` modified +7/-0 (7 lines); hunks: -23,6 +23,7; -34,6 +35,11; symbols: validate_platform, HYV4FlashDecoderLayer, __init__, HYV4FlashForCausalLM
  - `vllm/models/hy_v4_flash/nvidia/vl_model.py` modified +2/-1 (3 lines); hunks: -19,7 +19,7; -73,6 +73,7 @@ class HYV4FlashVLForConditionalGeneration(HYV4VLForConditional...; symbols: HYV4FlashVLProcessingInfo, HYV4FlashVLForConditionalGeneration, __init__
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4_flash/nvidia/model.py
@@ -23,6 +23,7 @@
+from vllm.platforms import current_platform
@@ -34,6 +35,11 @@
+def validate_platform() -> None:
+    if not current_platform.is_cuda():
+        raise NotImplementedError("HYV4 Flash requires NVIDIA CUDA")
@@ -274,6 +280,7 @@ class HYV4FlashForCausalLM(HYV4ForCausalLM):
diff -- vllm/models/hy_v4_flash/nvidia/vl_model.py
@@ -19,7 +19,7 @@
-from .model import HYV4FlashForCausalLM
+from .model import HYV4FlashForCausalLM, validate_platform
@@ -73,6 +73,7 @@ class HYV4FlashVLForConditionalGeneration(HYV4VLForConditionalGeneration):
+        validate_platform()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4_flash/nvidia/model.py` modified +7/-0; `vllm/models/hy_v4_flash/nvidia/vl_model.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4_flash/nvidia/model.py`, `vllm/models/hy_v4_flash/nvidia/vl_model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68651 - [HY4 Flash][Spec Decode] Allow DecodeBenchConnector and synthetic DFly acceptance

- Link: https://github.com/vllm-project/vllm/pull/68651
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_flash_decode_bench_config.py`, `vllm/models/hy_v4/nvidia/dfly_speculator.py`; associated commits `cc093c3c6246`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +74/-3, 113 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_flash_decode_bench_config.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: test_dfly_speculator_config_allows_standard_and_synthetic, test_dfly_speculator_config_rejects_unknown_rejection_method, test_dfly_speculator_allows_decode_bench_connector_and_rejects_pd, make_cfg, touching `test_dfly_speculator_config_allows_standard_and_synthetic, test_dfly_speculator_config_rejects_unknown_rejection_method, test_dfly_speculator_allows_decode_bench_connector_and_rejects_pd`; `vllm/models/hy_v4/nvidia/dfly_speculator.py` modified +5/-1 (6 lines); hunks: -115,7 +115,11 @@ def __init__(self, vllm_config: VllmConfig, device: torch.d...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/hy_v4/test_flash_decode_bench_config.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: test_dfly_speculator_config_allows_standard_and_synthetic, test_dfly_speculator_config_rejects_unknown_rejection_method, test_dfly_speculator_allows_decode_bench_connector_and_rejects_pd, make_cfg
  - `vllm/models/hy_v4/nvidia/dfly_speculator.py` modified +5/-1 (6 lines); hunks: -115,7 +115,11 @@ def __init__(self, vllm_config: VllmConfig, device: torch.d...; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_flash_decode_bench_config.py
@@ -0,0 +1,64 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Unit tests for HY4-Flash DecodeBenchConnector and DFly synthetic acceptance."""
+from types import SimpleNamespace
+import pytest
+import torch
diff -- vllm/models/hy_v4/nvidia/dfly_speculator.py
@@ -115,7 +115,11 @@ def __init__(self, vllm_config: VllmConfig, device: torch.device):
-        if vllm_config.kv_transfer_config is not None:
+        kv_transfer = vllm_config.kv_transfer_config
+        if (
+            kv_transfer is not None
+            and kv_transfer.kv_connector != "DecodeBenchConnector"
+        ):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_flash_decode_bench_config.py` added +64/-0
  - runtime: `vllm/models/hy_v4/nvidia/dfly_speculator.py` modified +5/-1
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_flash_decode_bench_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69274 - [Spec Decode][HY4] Allow DFly on any compressed-tensors target scheme (NVFP4)

- Link: https://github.com/vllm-project/vllm/pull/69274
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/dfly_config.py`, `vllm/models/hy_v4/nvidia/dfly.py`; associated commits `1d9f8058bf8b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +159/-15, 233 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/dfly_config.py` modified +17/-8 (25 lines); hunks: -93,6 +93,18 @@ def _validate_checkpoint_quantization(config: object) -> None:; -231,9 +243,7 @@ def adapt_draft_model_config(cls, spec: "SpeculativeConfig")...; symbols: _validate_checkpoint_quantization, _validate_dfly_quantization, _derive_dfly_config, adapt_draft_model_config, touching `_validate_checkpoint_quantization, _validate_dfly_quantization, _derive_dfly_config`; `vllm/models/hy_v4/nvidia/dfly.py` modified +9/-1 (10 lines); hunks: -69,7 +69,15 @@ def get_scheme_dict(self, layer: nn.Module, layer_name: str |...; symbols: get_scheme_dict, touching `get_scheme_dict`.
- Code diff details:
  - `vllm/models/hy_v4/dfly_config.py` modified +17/-8 (25 lines); hunks: -93,6 +93,18 @@ def _validate_checkpoint_quantization(config: object) -> None:; -231,9 +243,7 @@ def adapt_draft_model_config(cls, spec: "SpeculativeConfig")...; symbols: _validate_checkpoint_quantization, _validate_dfly_quantization, _derive_dfly_config, adapt_draft_model_config
  - `vllm/models/hy_v4/nvidia/dfly.py` modified +9/-1 (10 lines); hunks: -69,7 +69,15 @@ def get_scheme_dict(self, layer: nn.Module, layer_name: str |...; symbols: get_scheme_dict
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/dfly_config.py
@@ -93,6 +93,18 @@ def _validate_checkpoint_quantization(config: object) -> None:
+def _validate_dfly_quantization(config: object) -> None:
+    if isinstance(config, dict) and config.get("quant_method") == "compressed-tensors":
+        # Any layer scheme works for the target; draft layers check their own.
+        # An empty transform_config means no transforms.
+        if config.get("kv_cache_scheme") is not None or config.get("transform_config"):
+            raise ValueError(
diff -- vllm/models/hy_v4/nvidia/dfly.py
@@ -69,7 +69,15 @@ def get_scheme_dict(self, layer: nn.Module, layer_name: str | None = None):
-            if not isinstance(weights, QuantizationArgs) or weights.num_bits != 8:
+            activations = scheme["input_activations"]
+            if not (
+                isinstance(weights, QuantizationArgs)
+                and isinstance(activations, QuantizationArgs)
+                and self._is_fp8_w8a8(weights, activations)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/dfly_config.py` modified +17/-8; `vllm/models/hy_v4/nvidia/dfly.py` modified +9/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4/dfly_config.py`, `vllm/models/hy_v4/nvidia/dfly.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68770 - [Model][PERF] HY4 Flash Improvement

- Link: https://github.com/vllm-project/vllm/pull/68770
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_hy_v4_flash_kernels.py`, `tests/kernels/test_hy_v4_ihc_boundary.py`, `tests/kernels/test_hy_v4_sparse_decode.py`, `vllm/models/hy_v4/nvidia/attention.py`, `vllm/models/hy_v4/nvidia/flashmla_sparse.py` and 15 files; associated commits `e4ac61ae44d1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +4929/-481, 6119 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py` modified +484/-125 (609 lines); hunks: -1,149 +1,508; symbols: fwht_quantize, _butterfly, _fwht32, _rope_frequency, touching `fwht_quantize, _butterfly, _fwht32`; `vllm/models/hy_v4/nvidia/flashmla_sparse.py` modified +156/-0 (156 lines); hunks: -20,16 +20,21; -93,6 +98,21 @@ def __init__(; symbols: __init__, _validate_sinks, process_weights_after_loading, reserve_workspace, touching `__init__, _validate_sinks, process_weights_after_loading`; `vllm/models/hy_v4_flash/nvidia/compressed_indexer.py` modified +62/-59 (121 lines); hunks: -3,13 +3,17; -22,14 +26,7; symbols: __init__, forward, touching `__init__, forward`; `vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py` modified +62/-24 (86 lines); hunks: -7,10 +7,10; -21,7 +21,7 @@ def _group_prefix(; symbols: _group_prefix, _gather_groups, touching `_group_prefix, _gather_groups`.
- Code diff details:
  - `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py` modified +484/-125 (609 lines); hunks: -1,149 +1,508; symbols: fwht_quantize, _butterfly, _fwht32, _rope_frequency
  - `vllm/models/hy_v4/nvidia/flashmla_sparse.py` modified +156/-0 (156 lines); hunks: -20,16 +20,21; -93,6 +98,21 @@ def __init__(; symbols: __init__, _validate_sinks, process_weights_after_loading, reserve_workspace
  - `vllm/models/hy_v4_flash/nvidia/compressed_indexer.py` modified +62/-59 (121 lines); hunks: -3,13 +3,17; -22,14 +26,7; symbols: __init__, forward
  - `vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py` modified +62/-24 (86 lines); hunks: -7,10 +7,10; -21,7 +21,7 @@ def _group_prefix(; symbols: _group_prefix, _gather_groups
  - `vllm/models/hy_v4/nvidia/model.py` modified +72/-3 (75 lines); hunks: -77,7 +77,7; -96,6 +96,14 @@ def _normalize_hyv4_config(config: PreTrainedConfig) -> PreTr...; symbols: _normalize_hyv4_config, IHCCarry, HYV4DecoderLayer, __init__
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4_flash/nvidia/indexpool_ops.py
@@ -1,149 +1,508 @@
-"""Coarse IndexPool mathematics, independent of cache allocation."""
+"""Coarse IndexPool mathematics, independent of cache allocation.
+Every decode step runs these per DSA layer, so each stage is a single Triton
+kernel instead of a chain of eager elementwise ops.
+"""
-import torch.nn.functional as F
diff -- vllm/models/hy_v4/nvidia/flashmla_sparse.py
@@ -20,16 +20,21 @@
+import math
+from vllm.config import get_current_vllm_config
+from vllm.platforms import current_platform
+from vllm.utils.flashinfer import has_flashinfer
+from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
@@ -93,6 +98,21 @@ def __init__(
diff -- vllm/models/hy_v4_flash/nvidia/compressed_indexer.py
@@ -3,13 +3,17 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py` modified +484/-125; `vllm/models/hy_v4/nvidia/flashmla_sparse.py` modified +156/-0; `vllm/models/hy_v4_flash/nvidia/compressed_indexer.py` modified +62/-59; `vllm/models/hy_v4_flash/nvidia/indexpool_prepare.py` modified +62/-24; `vllm/models/hy_v4/nvidia/model.py` modified +72/-3; `vllm/models/hy_v4_flash/nvidia/moe.py` modified +55/-11
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py`, `vllm/models/hy_v4/nvidia/flashmla_sparse.py`, `vllm/models/hy_v4_flash/nvidia/compressed_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69472 - [Docs] Fix HY4 Flash IndexPool API reference warnings

- Link: https://github.com/vllm-project/vllm/pull/69472
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py`; associated commits `71985a963325`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +25/-16, 69 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py` modified +25/-16 (41 lines); hunks: -6,6 +6,8; -303,7 +305,13 @@ def _rope_arguments(positions, parameters, device):; symbols: _rope_arguments, quantize_query, touching `_rope_arguments, quantize_query`.
- Code diff details:
  - `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py` modified +25/-16 (41 lines); hunks: -6,6 +6,8; -303,7 +305,13 @@ def _rope_arguments(positions, parameters, device):; symbols: _rope_arguments, quantize_query
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4_flash/nvidia/indexpool_ops.py
@@ -6,6 +6,8 @@
+from typing import Any
@@ -303,7 +305,13 @@ def _rope_arguments(positions, parameters, device):
-def quantize_query(query, head_weights, positions, parameters, padded_heads):
+def quantize_query(
+    query: torch.Tensor,
+    head_weights: torch.Tensor,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py` modified +25/-16
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4_flash/nvidia/indexpool_ops.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68661 - [HY4 Flash][MoE] Allow passthrough all2all backend with DP

- Link: https://github.com/vllm-project/vllm/pull/68661
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_flash_dp_config.py`, `vllm/models/hy_v4_flash/configs.py`; associated commits `504c9fc5aac5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +48/-2, 79 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_flash_dp_config.py` added +43/-0 (43 lines); hunks: -0,0 +1,43; symbols: _make_parallel, test_flash_dp_allows_supported_all2all_backends, test_flash_dp_rejects_unsupported_all2all_backends, touching `_make_parallel, test_flash_dp_allows_supported_all2all_backends, test_flash_dp_rejects_unsupported_all2all_backends`; `vllm/models/hy_v4_flash/configs.py` modified +2/-2 (4 lines); hunks: -306,8 +306,8 @@ def verify_parallel_config(self, parallel: "ParallelConfig")...; symbols: verify_parallel_config, rope_for_layer, touching `verify_parallel_config, rope_for_layer`.
- Code diff details:
  - `tests/models/hy_v4/test_flash_dp_config.py` added +43/-0 (43 lines); hunks: -0,0 +1,43; symbols: _make_parallel, test_flash_dp_allows_supported_all2all_backends, test_flash_dp_rejects_unsupported_all2all_backends
  - `vllm/models/hy_v4_flash/configs.py` modified +2/-2 (4 lines); hunks: -306,8 +306,8 @@ def verify_parallel_config(self, parallel: "ParallelConfig")...; symbols: verify_parallel_config, rope_for_layer
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_flash_dp_config.py
@@ -0,0 +1,43 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Unit tests for HY4-Flash DP/EP parallel config validation."""
+from types import SimpleNamespace
+import pytest
+from vllm.models.hy_v4_flash.configs import HYV4FlashConfig
diff -- vllm/models/hy_v4_flash/configs.py
@@ -306,8 +306,8 @@ def verify_parallel_config(self, parallel: "ParallelConfig") -> None:
-        if parallel.all2all_backend != "allgather_reducescatter":
-            raise ValueError("Flash DP requires allgather_reducescatter")
+        if parallel.all2all_backend not in ("allgather_reducescatter", "passthrough"):
+            raise ValueError("Flash DP requires allgather_reducescatter or passthrough")
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_flash_dp_config.py` added +43/-0
  - runtime: `vllm/models/hy_v4_flash/configs.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_flash_dp_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69426 - [EPD] Support metadata-only images and videos for HY4 and HY4 Flash

- Link: https://github.com/vllm-project/vllm/pull/69426
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_hy_v4.py`; associated commits `341b2b31f321`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +201/-34, 306 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_hy_v4.py` added +95/-0 (95 lines); hunks: -0,0 +1,95; symbols: test_hy_v4_accepts_placeholder_metadata_on_consumer, test_hy_v4_rejects_invalid_or_disabled_placeholder_metadata, test_hy_v4_rejects_invalid_video_timestamps, test_hy_v4_projector_outputs_contiguous_embeddings, touching `test_hy_v4_accepts_placeholder_metadata_on_consumer, test_hy_v4_rejects_invalid_or_disabled_placeholder_metadata, test_hy_v4_rejects_invalid_video_timestamps`; `vllm/models/hy_v4/nvidia/mm_preprocess.py` modified +96/-32 (128 lines); hunks: -11,6 +11,7; -34,14 +35,83; symbols: _get_vision_fields, HYV4VLDataParser, __init__, _parse_metadata, touching `_get_vision_fields, HYV4VLDataParser, __init__`; `vllm/models/hy_v4_flash/nvidia/vl_model.py` modified +6/-1 (7 lines); hunks: -2,6 +2,7; -91,7 +92,11 @@ def get_model_state_cls():; symbols: get_model_state_cls, load_weights, touching `get_model_state_cls, load_weights`; `vllm/models/hy_v4/nvidia/vision.py` modified +3/-1 (4 lines); hunks: -276,7 +276,9 @@ def forward(self, x):; symbols: forward, HYV4VisionTransformer, touching `forward, HYV4VisionTransformer`.
- Code diff details:
  - `tests/models/multimodal/processing/test_hy_v4.py` added +95/-0 (95 lines); hunks: -0,0 +1,95; symbols: test_hy_v4_accepts_placeholder_metadata_on_consumer, test_hy_v4_rejects_invalid_or_disabled_placeholder_metadata, test_hy_v4_rejects_invalid_video_timestamps, test_hy_v4_projector_outputs_contiguous_embeddings
  - `vllm/models/hy_v4/nvidia/mm_preprocess.py` modified +96/-32 (128 lines); hunks: -11,6 +11,7; -34,14 +35,83; symbols: _get_vision_fields, HYV4VLDataParser, __init__, _parse_metadata
  - `vllm/models/hy_v4_flash/nvidia/vl_model.py` modified +6/-1 (7 lines); hunks: -2,6 +2,7; -91,7 +92,11 @@ def get_model_state_cls():; symbols: get_model_state_cls, load_weights
  - `vllm/models/hy_v4/nvidia/vision.py` modified +3/-1 (4 lines); hunks: -276,7 +276,9 @@ def forward(self, x):; symbols: forward, HYV4VisionTransformer
  - `vllm/models/hy_v4/nvidia/vl_model.py` modified +1/-0 (1 lines); hunks: -94,6 +94,7 @@ class HYV4VLForConditionalGeneration(; symbols: HYV4VLForConditionalGeneration, get_placeholder_str
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_hy_v4.py
@@ -0,0 +1,95 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+import torch
+from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
+from vllm.models.hy_v4.nvidia.mm_preprocess import HYV4VLDataParser
diff -- vllm/models/hy_v4/nvidia/mm_preprocess.py
@@ -11,6 +11,7 @@
+    DictEmbeddingItems,
@@ -34,14 +35,83 @@
+def _get_vision_fields(inputs, temporal_patch_size):
+    result = {}
+    for modality, pixel_key in (
+        ("image", "pixel_values"),
diff -- vllm/models/hy_v4_flash/nvidia/vl_model.py
@@ -2,6 +2,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_hy_v4.py` added +95/-0
  - runtime: `vllm/models/hy_v4/nvidia/mm_preprocess.py` modified +96/-32; `vllm/models/hy_v4_flash/nvidia/vl_model.py` modified +6/-1; `vllm/models/hy_v4/nvidia/vision.py` modified +3/-1; `vllm/models/hy_v4/nvidia/vl_model.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_hy_v4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68839 - [Model][ROCm] Hy4 and Hy4-Flash enablement and recipe on ROCm

- Link: https://github.com/vllm-project/vllm/pull/68839
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/tencent/Hy4-flash.yaml`, `recipes/models/tencent/Hy4.yaml`, `rust/src/chat/src/multimodal/models/hy_v4_vl.rs`, `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs`, `tests/kernels/test_hy_v4_flash_kernels.py` and 52 files; associated commits `3a5ae75953d5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +6183/-1015, 8050 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/common/dfly_speculator.py` added +600/-0 (600 lines); hunks: -0,0 +1,600; symbols: DFlyProposeInputs, HYV4DFlyQueryModel, __init__, forward, touching `DFlyProposeInputs, HYV4DFlyQueryModel, __init__`; `vllm/models/hy_v4/nvidia/dfly_speculator.py` modified +6/-584 (590 lines); hunks: -1,591 +1,13; symbols: DFlyProposeInputs, HYV4DFlyQueryModel, __init__, forward, touching `DFlyProposeInputs, HYV4DFlyQueryModel, __init__`; `tests/models/hy_v4_flash/test_rocm_modules.py` added +536/-0 (536 lines); hunks: -0,0 +1,536; symbols: _is_rocm_gfx950, _seed, _coordinates, _rms, touching `_is_rocm_gfx950, _seed, _coordinates`; `vllm/models/hy_v4/amd/dfly.py` added +532/-0 (532 lines); hunks: -0,0 +1,532; symbols: HYV4DFlyQuantizationConfig, for_model, get_scheme_dict, HYV4DFlyFusion, touching `HYV4DFlyQuantizationConfig, for_model, get_scheme_dict`.
- Code diff details:
  - `vllm/models/hy_v4/common/dfly_speculator.py` added +600/-0 (600 lines); hunks: -0,0 +1,600; symbols: DFlyProposeInputs, HYV4DFlyQueryModel, __init__, forward
  - `vllm/models/hy_v4/nvidia/dfly_speculator.py` modified +6/-584 (590 lines); hunks: -1,591 +1,13; symbols: DFlyProposeInputs, HYV4DFlyQueryModel, __init__, forward
  - `tests/models/hy_v4_flash/test_rocm_modules.py` added +536/-0 (536 lines); hunks: -0,0 +1,536; symbols: _is_rocm_gfx950, _seed, _coordinates, _rms
  - `vllm/models/hy_v4/amd/dfly.py` added +532/-0 (532 lines); hunks: -0,0 +1,532; symbols: HYV4DFlyQuantizationConfig, for_model, get_scheme_dict, HYV4DFlyFusion
  - `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py` added +445/-0 (445 lines); hunks: -0,0 +1,445; symbols: _assert_front_packed, _stable_pack_reference, test_pack_live_indices_is_stable_compaction, test_packed_impl_rebuilds_indptr_from_live_counts
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/common/dfly_speculator.py
@@ -0,0 +1,600 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from collections.abc import Callable
+from copy import copy
+from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple
+import torch
diff -- vllm/models/hy_v4/nvidia/dfly_speculator.py
@@ -1,591 +1,13 @@
-from collections.abc import Callable
-from copy import copy
-from typing import Any, NamedTuple
-import torch
-from torch import nn
-from vllm.config import CUDAGraphMode, VllmConfig
diff -- tests/models/hy_v4_flash/test_rocm_modules.py
@@ -0,0 +1,536 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/common/dfly_speculator.py` added +600/-0; `vllm/models/hy_v4/nvidia/dfly_speculator.py` modified +6/-584; `vllm/models/hy_v4/amd/dfly.py` added +532/-0; `vllm/models/hy_v4_flash/common/model.py` added +309/-0; `vllm/models/hy_v4_flash/amd/indexpool_prepare.py` added +293/-0; `vllm/models/hy_v4_flash/nvidia/model.py` modified +11/-277
  - tests: `tests/models/hy_v4_flash/test_rocm_modules.py` added +536/-0; `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py` added +445/-0
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4_flash/test_rocm_modules.py`, `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69676 - [Model] Enable data-parallel multimodal encoder for HY4

- Link: https://github.com/vllm-project/vllm/pull/69676
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/common/vision.py`, `vllm/models/hy_v4/common/vl_model.py`; associated commits `5a8940b999d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +109/-5, 198 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/common/vision.py` modified +88/-1 (89 lines); hunks: -2,14 +2,19; -23,9 +28,11; symbols: load_weights, run_dp_sharded_hyv4_vision_tower, rank_items, touching `load_weights, run_dp_sharded_hyv4_vision_tower, rank_items`; `vllm/models/hy_v4/common/vl_model.py` modified +16/-3 (19 lines); hunks: -24,6 +24,7; -38,7 +39,7; symbols: HYV4VLForConditionalGeneration, __init__, embed_multimodal, touching `HYV4VLForConditionalGeneration, __init__, embed_multimodal`.
- Code diff details:
  - `vllm/models/hy_v4/common/vision.py` modified +88/-1 (89 lines); hunks: -2,14 +2,19; -23,9 +28,11; symbols: load_weights, run_dp_sharded_hyv4_vision_tower, rank_items
  - `vllm/models/hy_v4/common/vl_model.py` modified +16/-3 (19 lines); hunks: -24,6 +24,7; -38,7 +39,7; symbols: HYV4VLForConditionalGeneration, __init__, embed_multimodal
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/common/vision.py
@@ -2,14 +2,19 @@
+import itertools
-from vllm.distributed import get_tensor_model_parallel_world_size
+from vllm.distributed import (
+    get_tensor_model_parallel_rank,
+    get_tensor_model_parallel_world_size,
+    tensor_model_parallel_all_gather,
diff -- vllm/models/hy_v4/common/vl_model.py
@@ -24,6 +24,7 @@
+from vllm.model_executor.models.vision import is_vit_use_data_parallel
@@ -38,7 +39,7 @@
-from .vision import HYV4VisionTransformer
+from .vision import HYV4VisionTransformer, run_dp_sharded_hyv4_vision_tower
@@ -72,6 +73,7 @@ class HYV4VLForConditionalGeneration(
+    supports_encoder_tp_data = True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/common/vision.py` modified +88/-1; `vllm/models/hy_v4/common/vl_model.py` modified +16/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4/common/vision.py`, `vllm/models/hy_v4/common/vl_model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68365 - [HY4 Flash] Allow fp8_ds_mla KV cache on Flash sliding-window MLA

- Link: https://github.com/vllm-project/vllm/pull/68365
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py`, `vllm/models/hy_v4_flash/nvidia/attention.py`; associated commits `6e248ce820ab`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +160/-8, 234 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _flash_swa_layer, test_flash_swa_layer_serves_fp8_ds_mla, test_flash_swa_layer_rejects_nvfp4_ds_mla, touching `_flash_swa_layer, test_flash_swa_layer_serves_fp8_ds_mla, test_flash_swa_layer_rejects_nvfp4_ds_mla`; `vllm/model_executor/layers/attention/mla_attention.py` modified +22/-7 (29 lines); hunks: -461,6 +461,8 @@ class MLAAttention(nn.Module, AttentionLayerBase):; -527,13 +529,8 @@ def __init__(; symbols: MLAAttention, __init__, bind_kv_cache, touching `MLAAttention, __init__, bind_kv_cache`; `vllm/models/hy_v4_flash/nvidia/attention.py` modified +6/-1 (7 lines); hunks: -29,6 +29,11; -171,7 +176,7 @@ def __init__(self, vllm_config, config, layer_idx, topk_indi...; symbols: HYV4FlashMLAAttention, HYV4FlashAttention, __init__, touching `HYV4FlashMLAAttention, HYV4FlashAttention, __init__`.
- Code diff details:
  - `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _flash_swa_layer, test_flash_swa_layer_serves_fp8_ds_mla, test_flash_swa_layer_rejects_nvfp4_ds_mla
  - `vllm/model_executor/layers/attention/mla_attention.py` modified +22/-7 (29 lines); hunks: -461,6 +461,8 @@ class MLAAttention(nn.Module, AttentionLayerBase):; -527,13 +529,8 @@ def __init__(; symbols: MLAAttention, __init__, bind_kv_cache
  - `vllm/models/hy_v4_flash/nvidia/attention.py` modified +6/-1 (7 lines); hunks: -29,6 +29,11; -171,7 +176,7 @@ def __init__(self, vllm_config, config, layer_idx, topk_indi...; symbols: HYV4FlashMLAAttention, HYV4FlashAttention, __init__
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py
@@ -0,0 +1,86 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+import regex as re
+import torch
+from vllm.config import CacheConfig, ModelConfig, VllmConfig, set_current_vllm_config
diff -- vllm/model_executor/layers/attention/mla_attention.py
@@ -461,6 +461,8 @@ class MLAAttention(nn.Module, AttentionLayerBase):
+    # Models using a compatible paged sparse backend may opt in.
+    supports_fp8_ds_mla_sliding_window: ClassVar[bool] = False
@@ -527,13 +529,8 @@ def __init__(
-        if sliding_window is not None and kv_cache_dtype in (
-            "fp8_ds_mla",
-            "nvfp4_ds_mla",
diff -- vllm/models/hy_v4_flash/nvidia/attention.py
@@ -29,6 +29,11 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py` added +86/-0
  - runtime: `vllm/model_executor/layers/attention/mla_attention.py` modified +22/-7; `vllm/models/hy_v4_flash/nvidia/attention.py` modified +6/-1
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69780 - [Model][Perf] HY4: Use the fused iHC boundary op on all paths and fuse HY4 Flash q/kv-a projections

- Link: https://github.com/vllm-project/vllm/pull/69780
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_hy_v4_ihc_boundary.py`, `tests/models/hy_v4/test_sequence_parallel.py`, `vllm/models/hy_v4/nvidia/hc.py`, `vllm/models/hy_v4/nvidia/model.py`, `vllm/models/hy_v4_flash/nvidia/attention.py` and 6 files; associated commits `23b2463644a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +214/-57, 460 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/nvidia/hc.py` modified +81/-2 (83 lines); hunks: -12,7 +12,9; -236,6 +238,9 @@ def __init__(; symbols: __init__, reset_parameters, _pack_gate, fused_post, touching `__init__, reset_parameters, _pack_gate`; `vllm/models/hy_v4/nvidia/model.py` modified +35/-21 (56 lines); hunks: -187,11 +187,7 @@ def init_ihc_boundaries(self) -> None:; -213,6 +209,8 @@ def forward_ihc_fused(; symbols: init_ihc_boundaries, forward_ihc_fused, _deferred_reduce, forward, touching `init_ihc_boundaries, forward_ihc_fused, _deferred_reduce`; `tests/models/hy_v4/test_sequence_parallel.py` modified +19/-12 (31 lines); hunks: -26,18 +26,17 @@ def _check_ihc_rows(worker, sequence_parallel):; -49,12 +48,20 @@ def check_rows(module, args):; symbols: _check_ihc_rows, begin_layer, begin_step, check_rows, touching `_check_ihc_rows, begin_layer, begin_step`; `vllm/models/hy_v4_flash/nvidia/attention.py` modified +9/-15 (24 lines); hunks: -14,7 +14,7; -37,7 +37,7 @@ class HYV4FlashMLAAttention(MLAAttention):; symbols: HYV4FlashMLAAttention, HYV4FlashAttention, __init__, touching `HYV4FlashMLAAttention, HYV4FlashAttention, __init__`.
- Code diff details:
  - `vllm/models/hy_v4/nvidia/hc.py` modified +81/-2 (83 lines); hunks: -12,7 +12,9; -236,6 +238,9 @@ def __init__(; symbols: __init__, reset_parameters, _pack_gate, fused_post
  - `vllm/models/hy_v4/nvidia/model.py` modified +35/-21 (56 lines); hunks: -187,11 +187,7 @@ def init_ihc_boundaries(self) -> None:; -213,6 +209,8 @@ def forward_ihc_fused(; symbols: init_ihc_boundaries, forward_ihc_fused, _deferred_reduce, forward
  - `tests/models/hy_v4/test_sequence_parallel.py` modified +19/-12 (31 lines); hunks: -26,18 +26,17 @@ def _check_ihc_rows(worker, sequence_parallel):; -49,12 +48,20 @@ def check_rows(module, args):; symbols: _check_ihc_rows, begin_layer, begin_step, check_rows
  - `vllm/models/hy_v4_flash/nvidia/attention.py` modified +9/-15 (24 lines); hunks: -14,7 +14,7; -37,7 +37,7 @@ class HYV4FlashMLAAttention(MLAAttention):; symbols: HYV4FlashMLAAttention, HYV4FlashAttention, __init__
  - `vllm/models/hy_v4_flash/nvidia/model.py` modified +10/-2 (12 lines); hunks: -128,7 +128,7 @@ def forward(; -142,6 +142,9 @@ def forward(; symbols: forward, HYV4FlashForCausalLM
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/nvidia/hc.py
@@ -12,7 +12,9 @@
-CUDA op; `HYV4DecoderLayer` uses it across layers when it is available.
+CUDA op; `HYV4DecoderLayer` uses it across layers when it is available. The
+same op also runs a lone post step and the last post with the head and the
+final norm.
@@ -236,6 +238,9 @@ def __init__(
+        self.packed_gate: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
diff -- vllm/models/hy_v4/nvidia/model.py
@@ -187,11 +187,7 @@ def init_ihc_boundaries(self) -> None:
-        if (
-            self.enable_ihc
-            and not self.defer_reduction
-            and IHCBoundary.supported(self.config)
-        ):
+        if self.enable_ihc and IHCBoundary.supported(self.config):
diff -- tests/models/hy_v4/test_sequence_parallel.py
@@ -26,18 +26,17 @@ def _check_ihc_rows(worker, sequence_parallel):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/nvidia/hc.py` modified +81/-2; `vllm/models/hy_v4/nvidia/model.py` modified +35/-21; `vllm/models/hy_v4_flash/nvidia/attention.py` modified +9/-15; `vllm/models/hy_v4_flash/nvidia/model.py` modified +10/-2
  - tests: `tests/models/hy_v4/test_sequence_parallel.py` modified +19/-12; `tests/kernels/test_hy_v4_ihc_boundary.py` modified +41/-0
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_sequence_parallel.py`, `tests/kernels/test_hy_v4_ihc_boundary.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70004 - [ROCm][HY4] fp8_ds_mla with sinks, ShardQ and iHC sequence parallelism on ROCm

- Link: https://github.com/vllm-project/vllm/pull/70004
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/tencent/Hy4-flash.yaml`, `recipes/models/tencent/Hy4.yaml`, `tests/models/hy_v4/test_dfly_config.py`, `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py`, `tests/models/hy_v4/test_sequence_parallel.py` and 16 files; associated commits `54b5e7fa62e8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +518/-117, 1279 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_shardq_sinks.py` modified +137/-12 (149 lines); hunks: -1,11 +1,14; -28,15 +31,121; symbols: _rocm_sink_check, reference, check, _check_sinks, touching `_rocm_sink_check, reference, check`; `vllm/models/hy_v4/amd/model.py` modified +49/-2 (51 lines); hunks: -34,6 +34,7; -58,6 +59,12; symbols: __init__, _forward_ihc, touching `__init__, _forward_ihc`; `vllm/models/hy_v4/amd/aiter_mla_sparse.py` modified +30/-0 (30 lines); hunks: -9,12 +9,17; -107,3 +112,28 @@ def supports_pcp(cls):; symbols: supports_pcp, supports_dcp, HYV4ShardQAiterMLASparseImpl, __init__, touching `supports_pcp, supports_dcp, HYV4ShardQAiterMLASparseImpl`; `vllm/models/hy_v4/common/sequence_parallel.py` added +30/-0 (30 lines); hunks: -0,0 +1,30; symbols: ihc_sequence_parallel_enabled, touching `ihc_sequence_parallel_enabled`.
- Code diff details:
  - `tests/models/hy_v4/test_shardq_sinks.py` modified +137/-12 (149 lines); hunks: -1,11 +1,14; -28,15 +31,121; symbols: _rocm_sink_check, reference, check, _check_sinks
  - `vllm/models/hy_v4/amd/model.py` modified +49/-2 (51 lines); hunks: -34,6 +34,7; -58,6 +59,12; symbols: __init__, _forward_ihc
  - `vllm/models/hy_v4/amd/aiter_mla_sparse.py` modified +30/-0 (30 lines); hunks: -9,12 +9,17; -107,3 +112,28 @@ def supports_pcp(cls):; symbols: supports_pcp, supports_dcp, HYV4ShardQAiterMLASparseImpl, __init__
  - `vllm/models/hy_v4/common/sequence_parallel.py` added +30/-0 (30 lines); hunks: -0,0 +1,30; symbols: ihc_sequence_parallel_enabled
  - `vllm/models/hy_v4/nvidia/model.py` modified +7/-21 (28 lines); hunks: -31,7 +31,6; -67,6 +66,10; symbols: _normalize_hyv4_config, __init__, forward
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_shardq_sinks.py
@@ -1,11 +1,14 @@
+from types import SimpleNamespace
+    AttentionConfig,
@@ -28,15 +31,121 @@
+_SINK_CASES = [(1, 64, False), (2, 32, True), (8, 64, False)]
+if current_platform.is_rocm():
+    # TP2 at 32 heads checks the head-tile gate; 16 keeps ShardQ on at TP2.
diff -- vllm/models/hy_v4/amd/model.py
@@ -34,6 +34,7 @@
+    tensor_model_parallel_all_reduce,
@@ -58,6 +59,12 @@
+from vllm.models.common.ops.sequence_parallel import (
+    is_sequence_parallel_active,
+    sp_all_gather,
+    sp_reduce_scatter,
diff -- vllm/models/hy_v4/amd/aiter_mla_sparse.py
@@ -9,12 +9,17 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_shardq_sinks.py` modified +137/-12; `tests/models/hy_v4/test_sequence_parallel.py` modified +15/-3
  - runtime: `vllm/models/hy_v4/amd/model.py` modified +49/-2; `vllm/models/hy_v4/amd/aiter_mla_sparse.py` modified +30/-0; `vllm/models/hy_v4/common/sequence_parallel.py` added +30/-0; `vllm/models/hy_v4/nvidia/model.py` modified +7/-21; `vllm/models/hy_v4/common/sinks.py` added +21/-0; `vllm/models/hy_v4_flash/amd/attention.py` modified +10/-4
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_shardq_sinks.py`, `tests/models/hy_v4/test_sequence_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69573 - [Bugfix][Model] Hy4 VL: emit encoder graph axis keys only with video

- Link: https://github.com/vllm-project/vllm/pull/69573
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_hy_v4_flash_kernels.py`, `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py`, `tests/models/hy_v4_flash/test_rocm_modules.py`, `tests/models/hy_v4_flash/test_rocm_sparse_indices.py`, `vllm/models/hy_v4/common/vl_cudagraph.py`; associated commits `29fa74e654c6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +288/-132, 713 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py` modified +146/-67 (213 lines); hunks: -8,11 +8,18; -21,11 +28,98; symbols: hyv4_vllm_config, _impl, _decode_metadata, _assert_front_packed, touching `hyv4_vllm_config, _impl, _decode_metadata`; `tests/models/hy_v4_flash/test_rocm_modules.py` modified +44/-28 (72 lines); hunks: -372,12 +372,20 @@ def test_compressed_indexer_without_tokens_returns_dead_rows(; -391,6 +399,36 @@ def aiter_env(request, monkeypatch):; symbols: test_compressed_indexer_without_tokens_returns_dead_rows, _aiter_drops_fp8_swiglu_limit, aiter_env, moe_vllm_config, touching `test_compressed_indexer_without_tokens_returns_dead_rows, _aiter_drops_fp8_swiglu_limit, aiter_env`; `vllm/models/hy_v4/common/vl_cudagraph.py` modified +15/-7 (22 lines); hunks: -103,6 +103,18 @@ def _get_pixel_values(self, mm_kwargs: dict[str, Any]) -> t...; -142,11 +154,7 @@ def get_encoder_cudagraph_config(self) -> EncoderCudaGraphC...; symbols: _get_pixel_values, _pixel_key, _video_enabled, _axis_keys, touching `_get_pixel_values, _pixel_key, _video_enabled`; `tests/models/hy_v4_flash/test_rocm_sparse_indices.py` modified +13/-5 (18 lines); hunks: -5,8 +5,6; -20,6 +18,9; symbols: _window_metadata, touching `_window_metadata`.
- Code diff details:
  - `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py` modified +146/-67 (213 lines); hunks: -8,11 +8,18; -21,11 +28,98; symbols: hyv4_vllm_config, _impl, _decode_metadata, _assert_front_packed
  - `tests/models/hy_v4_flash/test_rocm_modules.py` modified +44/-28 (72 lines); hunks: -372,12 +372,20 @@ def test_compressed_indexer_without_tokens_returns_dead_rows(; -391,6 +399,36 @@ def aiter_env(request, monkeypatch):; symbols: test_compressed_indexer_without_tokens_returns_dead_rows, _aiter_drops_fp8_swiglu_limit, aiter_env, moe_vllm_config
  - `vllm/models/hy_v4/common/vl_cudagraph.py` modified +15/-7 (22 lines); hunks: -103,6 +103,18 @@ def _get_pixel_values(self, mm_kwargs: dict[str, Any]) -> t...; -142,11 +154,7 @@ def get_encoder_cudagraph_config(self) -> EncoderCudaGraphC...; symbols: _get_pixel_values, _pixel_key, _video_enabled, _axis_keys
  - `tests/models/hy_v4_flash/test_rocm_sparse_indices.py` modified +13/-5 (18 lines); hunks: -5,8 +5,6; -20,6 +18,9; symbols: _window_metadata
  - `tests/kernels/test_hy_v4_flash_kernels.py` modified +30/-14 (44 lines); hunks: -451,6 +451,8 @@ def test_ngram_hashes():; -463,9 +465,14 @@ def _engram_config(**overrides):; symbols: test_ngram_hashes, _engram_config, _hash_state, rms
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_rocm_aiter_mla_sparse.py
@@ -8,11 +8,18 @@
+import dataclasses
+from vllm.config import (
+    ModelConfig,
+    SchedulerConfig,
+    VllmConfig,
+    set_current_vllm_config,
diff -- tests/models/hy_v4_flash/test_rocm_modules.py
@@ -372,12 +372,20 @@ def test_compressed_indexer_without_tokens_returns_dead_rows(
-    "AITER FP8 block-scale fused MoE (AiterFp8BlockExperts) ignores "
+    "AITER < 0.1.30 FP8 block-scale fused MoE (AiterFp8BlockExperts) ignores "
-    "VLLM_ROCM_USE_AITER=1"
+    "VLLM_ROCM_USE_AITER=1; fixed by ROCm/aiter#7019"
+def _aiter_drops_fp8_swiglu_limit() -> bool:
+    from importlib.metadata import version
diff -- vllm/models/hy_v4/common/vl_cudagraph.py
@@ -103,6 +103,18 @@ def _get_pixel_values(self, mm_kwargs: dict[str, Any]) -> torch.Tensor:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py` modified +146/-67; `tests/models/hy_v4_flash/test_rocm_modules.py` modified +44/-28; `tests/models/hy_v4_flash/test_rocm_sparse_indices.py` modified +13/-5; `tests/kernels/test_hy_v4_flash_kernels.py` modified +30/-14
  - runtime: `vllm/models/hy_v4/common/vl_cudagraph.py` modified +15/-7
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_rocm_aiter_mla_sparse.py`, `tests/models/hy_v4_flash/test_rocm_modules.py`, `tests/models/hy_v4_flash/test_rocm_sparse_indices.py`, `tests/kernels/test_hy_v4_flash_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69404 - [Bugfix] Hy4-flash Engram: hash padded-vocab ids as pad, reject microbatching

- Link: https://github.com/vllm-project/vllm/pull/69404
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_hy_v4_flash_kernels.py`, `vllm/models/hy_v4_flash/common/engram.py`; associated commits `6841d5fd5ac3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +35/-6, 87 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4_flash/common/engram.py` modified +2/-1 (3 lines); hunks: -70,7 +70,8 @@ def load_lookup(self, value):; symbols: load_lookup, touching `load_lookup`; `tests/kernels/test_hy_v4_flash_kernels.py` modified +15/-1 (16 lines); hunks: -480,7 +480,7 @@ def _hash_state():; -568,6 +568,20 @@ def test_engram_head_range_partitions_heads(sizes, tp):; symbols: _hash_state, test_engram_head_range_partitions_heads, test_engram_lookup_hashes_ids_past_the_map_as_pad, _engram_checkpoint, touching `_hash_state, test_engram_head_range_partitions_heads, test_engram_lookup_hashes_ids_past_the_map_as_pad`.
- Code diff details:
  - `vllm/models/hy_v4_flash/common/engram.py` modified +2/-1 (3 lines); hunks: -70,7 +70,8 @@ def load_lookup(self, value):; symbols: load_lookup
  - `tests/kernels/test_hy_v4_flash_kernels.py` modified +15/-1 (16 lines); hunks: -480,7 +480,7 @@ def _hash_state():; -568,6 +568,20 @@ def test_engram_head_range_partitions_heads(sizes, tp):; symbols: _hash_state, test_engram_head_range_partitions_heads, test_engram_lookup_hashes_ids_past_the_map_as_pad, _engram_checkpoint
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4_flash/common/engram.py
@@ -70,7 +70,8 @@ def load_lookup(self, value):
-        self.token_map.extend(range(len(self.token_map), self.vocab_size))
+        pad = self.token_map[self.pad_token_id]
+        self.token_map.extend([pad] * (self.vocab_size - len(self.token_map)))
diff -- tests/kernels/test_hy_v4_flash_kernels.py
@@ -480,7 +480,7 @@ def _hash_state():
-    # A short map: ids past it keep their own id, as for added tokens.
+    # A short map: ids past it hash as the pad id.
@@ -568,6 +568,20 @@ def test_engram_head_range_partitions_heads(sizes, tp):
+def test_engram_lookup_hashes_ids_past_the_map_as_pad():
+    """Ids past the frozen map read as the pad id, as in the reference."""
+    from vllm.models.hy_v4_flash.common.engram import FlashEngramLayout
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4_flash/common/engram.py` modified +2/-1
  - tests: `tests/kernels/test_hy_v4_flash_kernels.py` modified +15/-1
- Risk and verification: The selected diff files include tests in `tests/kernels/test_hy_v4_flash_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70305 - [ROCm][CI] Fix HY4 sequence parallel test on the ROCm decoder layer

- Link: https://github.com/vllm-project/vllm/pull/70305
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_sequence_parallel.py`; associated commits `41f1a785f7ec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-2, 13 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_sequence_parallel.py` modified +3/-2 (5 lines); hunks: -56,9 +56,10 @@ def check_rows(layer, module, args):; symbols: check_rows, touching `check_rows`.
- Code diff details:
  - `tests/models/hy_v4/test_sequence_parallel.py` modified +3/-2 (5 lines); hunks: -56,9 +56,10 @@ def check_rows(layer, module, args):; symbols: check_rows
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_sequence_parallel.py
@@ -56,9 +56,10 @@ def check_rows(layer, module, args):
+        # The ROCm decoder layer has no fused boundaries.
-            (layer.ihc_attn_boundary, layer.hc_attn_layer),
-            (layer.ihc_mlp_boundary, layer.hc_mlp_layer),
+            (getattr(layer, "ihc_attn_boundary", None), layer.hc_attn_layer),
+            (getattr(layer, "ihc_mlp_boundary", None), layer.hc_mlp_layer),
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_sequence_parallel.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_sequence_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70300 - [Model] HY4 Flash: support pipeline parallelism and DFly with PD disaggregation

- Link: https://github.com/vllm-project/vllm/pull/70300
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_flash_decode_bench_config.py`, `vllm/models/hy_v4/common/dfly_speculator.py`, `vllm/models/hy_v4/common/dfly_target_reuse.py`, `vllm/models/hy_v4/nvidia/model.py`, `vllm/models/hy_v4_flash/common/engram.py` and 9 files; associated commits `5f1df80d3663`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +136/-62, 421 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4_flash/nvidia/model.py` modified +54/-16 (70 lines); hunks: -2,12 +2,16; -22,6 +26,7; symbols: HYV4FlashModel, __init__, forward, touching `HYV4FlashModel, __init__, forward`; `tests/models/hy_v4/test_flash_decode_bench_config.py` modified +21/-23 (44 lines); hunks: -31,34 +31,32 @@ def test_dfly_speculator_config_rejects_unknown_rejection_me...; symbols: test_dfly_speculator_config_rejects_unknown_rejection_method, test_dfly_speculator_allows_decode_bench_connector_and_rejects_pd, make_cfg, test_dfly_speculator_kv_connector_guard, touching `test_dfly_speculator_config_rejects_unknown_rejection_method, test_dfly_speculator_allows_decode_bench_connector_and_rejects_pd, make_cfg`; `vllm/models/hy_v4_flash/common/model.py` modified +18/-7 (25 lines); hunks: -13,10 +13,14; -38,19 +42,24 @@ class HYV4FlashModelMixin(nn.Module):; symbols: HYV4FlashModelMixin, init_engram, _record_part, load_weights, touching `HYV4FlashModelMixin, init_engram, _record_part`; `vllm/models/hy_v4/common/dfly_speculator.py` modified +8/-4 (12 lines); hunks: -123,11 +123,15 @@ def __init__(self, vllm_config: VllmConfig, device: torch....; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/hy_v4_flash/nvidia/model.py` modified +54/-16 (70 lines); hunks: -2,12 +2,16; -22,6 +26,7; symbols: HYV4FlashModel, __init__, forward
  - `tests/models/hy_v4/test_flash_decode_bench_config.py` modified +21/-23 (44 lines); hunks: -31,34 +31,32 @@ def test_dfly_speculator_config_rejects_unknown_rejection_me...; symbols: test_dfly_speculator_config_rejects_unknown_rejection_method, test_dfly_speculator_allows_decode_bench_connector_and_rejects_pd, make_cfg, test_dfly_speculator_kv_connector_guard
  - `vllm/models/hy_v4_flash/common/model.py` modified +18/-7 (25 lines); hunks: -13,10 +13,14; -38,19 +42,24 @@ class HYV4FlashModelMixin(nn.Module):; symbols: HYV4FlashModelMixin, init_engram, _record_part, load_weights
  - `vllm/models/hy_v4/common/dfly_speculator.py` modified +8/-4 (12 lines); hunks: -123,11 +123,15 @@ def __init__(self, vllm_config: VllmConfig, device: torch....; symbols: __init__
  - `vllm/models/hy_v4_flash/common/engram.py` modified +8/-1 (9 lines); hunks: -17,6 +17,8; -100,6 +102,11 @@ def head_range(sizes, tp, rank):; symbols: head_range, loads_dummy_weights, FlashNgramHashState, __init__
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4_flash/nvidia/model.py
@@ -2,12 +2,16 @@
+from itertools import islice
+from vllm.distributed import get_pp_group
-from vllm.model_executor.models.utils import WeightsMapper
+from vllm.model_executor.models.interfaces import SupportsMRoPE
+from vllm.model_executor.models.utils import WeightsMapper, copy_pp_buffers
@@ -22,6 +26,7 @@
diff -- tests/models/hy_v4/test_flash_decode_bench_config.py
@@ -31,34 +31,32 @@ def test_dfly_speculator_config_rejects_unknown_rejection_method():
-def test_dfly_speculator_allows_decode_bench_connector_and_rejects_pd(monkeypatch):
-    def make_cfg(connector: str) -> SimpleNamespace:
-        return SimpleNamespace(
-            cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
-            speculative_config=SimpleNamespace(kv_cache_dtype=None),
-            kv_transfer_config=SimpleNamespace(kv_connector=connector),
diff -- vllm/models/hy_v4_flash/common/model.py
@@ -13,10 +13,14 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4_flash/nvidia/model.py` modified +54/-16; `vllm/models/hy_v4_flash/common/model.py` modified +18/-7; `vllm/models/hy_v4/common/dfly_speculator.py` modified +8/-4; `vllm/models/hy_v4_flash/common/engram.py` modified +8/-1; `vllm/models/hy_v4/common/dfly_target_reuse.py` modified +5/-0; `vllm/models/hy_v4/nvidia/model.py` modified +3/-1
  - tests: `tests/models/hy_v4/test_flash_decode_bench_config.py` modified +21/-23
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_flash_decode_bench_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71212 - [Spec Decode] Give HY-V4 DFly draft layers a construction-time writable KV alias

- Link: https://github.com/vllm-project/vllm/pull/71212
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/amd/dfly.py`, `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4/common/dfly_target_reuse.py`, `vllm/models/hy_v4/nvidia/attention.py`, `vllm/models/hy_v4/nvidia/dfly.py` and 6 files; associated commits `5fc700aa394d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +49/-26, 246 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/common/dfly_target_reuse.py` modified +21/-17 (38 lines); hunks: -6,7 +6,8; -18,6 +19,25; symbols: target_kv_layer_names, HYV4DFlyTargetReuse, __init__, target_attention, touching `target_kv_layer_names, HYV4DFlyTargetReuse, __init__`; `vllm/model_executor/layers/attention/mla_attention.py` modified +15/-9 (24 lines); hunks: -488,6 +488,7 @@ def __init__(; -505,6 +506,7 @@ def __init__(; symbols: __init__, _uses_flat_kv_cache, writes_kv_cache, touching `__init__, _uses_flat_kv_cache, writes_kv_cache`; `vllm/models/hy_v4/amd/dfly.py` modified +3/-0 (3 lines); hunks: -43,6 +43,7; -267,6 +268,7 @@ def __init__(self, vllm_config: VllmConfig, prefix: str):; symbols: __init__, touching `__init__`; `vllm/models/hy_v4/nvidia/attention.py` modified +3/-0 (3 lines); hunks: -296,6 +296,7 @@ def __init__(; -520,6 +521,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/hy_v4/common/dfly_target_reuse.py` modified +21/-17 (38 lines); hunks: -6,7 +6,8; -18,6 +19,25; symbols: target_kv_layer_names, HYV4DFlyTargetReuse, __init__, target_attention
  - `vllm/model_executor/layers/attention/mla_attention.py` modified +15/-9 (24 lines); hunks: -488,6 +488,7 @@ def __init__(; -505,6 +506,7 @@ def __init__(; symbols: __init__, _uses_flat_kv_cache, writes_kv_cache
  - `vllm/models/hy_v4/amd/dfly.py` modified +3/-0 (3 lines); hunks: -43,6 +43,7; -267,6 +268,7 @@ def __init__(self, vllm_config: VllmConfig, prefix: str):; symbols: __init__
  - `vllm/models/hy_v4/nvidia/attention.py` modified +3/-0 (3 lines); hunks: -296,6 +296,7 @@ def __init__(; -520,6 +521,8 @@ def __init__(; symbols: __init__
  - `vllm/models/hy_v4/nvidia/dfly.py` modified +3/-0 (3 lines); hunks: -38,6 +38,7; -240,6 +241,7 @@ def __init__(self, vllm_config: VllmConfig, prefix: str):; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/common/dfly_target_reuse.py
@@ -6,7 +6,8 @@
-from vllm.config import VllmConfig
+from vllm.config import VllmConfig, get_layers_from_vllm_config
+from vllm.model_executor.layers.attention.mla_attention import MLAAttention
@@ -18,6 +19,25 @@
+def target_kv_layer_names(
+    vllm_config: VllmConfig, target_kv_layers: list[int]
diff -- vllm/model_executor/layers/attention/mla_attention.py
@@ -488,6 +488,7 @@ def __init__(
+        writes_shared_kv_cache: bool = False,
@@ -505,6 +506,7 @@ def __init__(
+        self.writes_shared_kv_cache = writes_shared_kv_cache
@@ -769,10 +771,10 @@ def __init__(
-        # KV-sharing layer lacks, and the MHA/MQA split must match across
-        # layers (FlashMLA's FP8 scheduler metadata is shared per batch).
diff -- vllm/models/hy_v4/amd/dfly.py
@@ -43,6 +43,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/common/dfly_target_reuse.py` modified +21/-17; `vllm/model_executor/layers/attention/mla_attention.py` modified +15/-9; `vllm/models/hy_v4/amd/dfly.py` modified +3/-0; `vllm/models/hy_v4/nvidia/attention.py` modified +3/-0; `vllm/models/hy_v4/nvidia/dfly.py` modified +3/-0; `vllm/models/hy_v4/amd/model.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4/common/dfly_target_reuse.py`, `vllm/model_executor/layers/attention/mla_attention.py`, `vllm/models/hy_v4/amd/dfly.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71287 - [Spec Decode] Enable adaptive verification for HY4 Flash DFly

- Link: https://github.com/vllm-project/vllm/pull/71287
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/common/dfly_speculator.py`, `vllm/models/hy_v4_flash/dfly_config.py`, `vllm/models/hy_v4_flash/nvidia/swa.py`; associated commits `a93eab708bd8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +190/-15, 266 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/common/dfly_speculator.py` modified +5/-13 (18 lines); hunks: -25,8 +25,6; -448,23 +446,17 @@ def _prepare_query(; symbols: _prepare_query, _sample_step, _query_attention_state, touching `_prepare_query, _sample_step, _query_attention_state`; `vllm/models/hy_v4_flash/nvidia/swa.py` modified +7/-1 (8 lines); hunks: -10,12 +10,18; symbols: FlashSparseMetadataBuilder, get_varlen_cudagraph_max_query_len, __init__, touching `FlashSparseMetadataBuilder, get_varlen_cudagraph_max_query_len, __init__`; `vllm/models/hy_v4_flash/dfly_config.py` modified +1/-0 (1 lines); hunks: -11,6 +11,7; symbols: HYV4FlashDFlySpeculatorConfig, verify_target_parallel_config, touching `HYV4FlashDFlySpeculatorConfig, verify_target_parallel_config`.
- Code diff details:
  - `vllm/models/hy_v4/common/dfly_speculator.py` modified +5/-13 (18 lines); hunks: -25,8 +25,6; -448,23 +446,17 @@ def _prepare_query(; symbols: _prepare_query, _sample_step, _query_attention_state
  - `vllm/models/hy_v4_flash/nvidia/swa.py` modified +7/-1 (8 lines); hunks: -10,12 +10,18; symbols: FlashSparseMetadataBuilder, get_varlen_cudagraph_max_query_len, __init__
  - `vllm/models/hy_v4_flash/dfly_config.py` modified +1/-0 (1 lines); hunks: -11,6 +11,7; symbols: HYV4FlashDFlySpeculatorConfig, verify_target_parallel_config
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/common/dfly_speculator.py
@@ -25,8 +25,6 @@
-from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
-from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
@@ -448,23 +446,17 @@ def _prepare_query(
-        if self.draft_logits is None:
-            return greedy_argmax(self.model.compute_logits(hidden))
-        return gumbel_sample(
diff -- vllm/models/hy_v4_flash/nvidia/swa.py
@@ -10,12 +10,18 @@
-from vllm.v1.attention.backend import AttentionCGSupport
+from vllm.v1.attention.backend import AttentionCGSupport, max_decode_query_len
+    require_uniform_decodes = False
+    @classmethod
+    def get_varlen_cudagraph_max_query_len(cls, vllm_config, kv_cache_spec):
+        # Both BF16 and mixed FP8 kernels use device per-token request indices.
diff -- vllm/models/hy_v4_flash/dfly_config.py
@@ -11,6 +11,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/common/dfly_speculator.py` modified +5/-13; `vllm/models/hy_v4_flash/nvidia/swa.py` modified +7/-1; `vllm/models/hy_v4_flash/dfly_config.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4/common/dfly_speculator.py`, `vllm/models/hy_v4_flash/nvidia/swa.py`, `vllm/models/hy_v4_flash/dfly_config.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71822 - [Recipe] Add HY4 MXFP4 deployment recipe

- Link: https://github.com/vllm-project/vllm/pull/71822
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/tencent/Hy4.yaml`; associated commits `49906af33c3a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +66/-10, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/tencent/Hy4.yaml` modified +66/-10 (76 lines).
- Code diff details:
  - `recipes/models/tencent/Hy4.yaml` modified +66/-10 (76 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/tencent/Hy4.yaml` modified +66/-10
- Risk and verification: The matched documentation or recipe is in `recipes/models/tencent/Hy4.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #68387 - [HY4 Flash] Capability 12 (DGX Spark) attention and ModelOpt NVFP4 experts

- Link: https://github.com/vllm-project/vllm/pull/68387
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4_flash/test_sm120_sink.py`, `tests/models/hy_v4_flash/test_sm120_sink_gpu.py`, `vllm/models/hy_v4/dfly_config.py`, `vllm/models/hy_v4/nvidia/attention.py`, `vllm/models/hy_v4_flash/common/model.py` and 7 files; associated commits `d71eef0cbbb8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +434/-15, 561 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4_flash/test_sm120_sink_gpu.py` added +165/-0 (165 lines); hunks: -0,0 +1,165; symbols: _pack_fp8_ds_mla, _unpack_fp8_ds_mla, _sm120_layer, _check_sink, touching `_pack_fp8_ds_mla, _unpack_fp8_ds_mla, _sm120_layer`; `vllm/models/hy_v4_flash/nvidia/sm120.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: FlashSM120Impl, __init__, _run_mqa_kernel, FlashSM120SparseBackend, touching `FlashSM120Impl, __init__, _run_mqa_kernel`; `tests/models/hy_v4_flash/test_sm120_sink.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: test_sm120_flash_backends_apply_sinks_under_the_shared_name, test_expert_weight_names_cover_modelopt_nvfp4, _verify_input_scales, test_global_input_scales_need_every_expert, touching `test_sm120_flash_backends_apply_sinks_under_the_shared_name, test_expert_weight_names_cover_modelopt_nvfp4, _verify_input_scales`; `vllm/models/hy_v4_flash/common/model.py` modified +28/-5 (33 lines); hunks: -24,7 +24,7; -116,12 +116,23 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, verify_loaded_parts, touching `load_weights, verify_loaded_parts`.
- Code diff details:
  - `tests/models/hy_v4_flash/test_sm120_sink_gpu.py` added +165/-0 (165 lines); hunks: -0,0 +1,165; symbols: _pack_fp8_ds_mla, _unpack_fp8_ds_mla, _sm120_layer, _check_sink
  - `vllm/models/hy_v4_flash/nvidia/sm120.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: FlashSM120Impl, __init__, _run_mqa_kernel, FlashSM120SparseBackend
  - `tests/models/hy_v4_flash/test_sm120_sink.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: test_sm120_flash_backends_apply_sinks_under_the_shared_name, test_expert_weight_names_cover_modelopt_nvfp4, _verify_input_scales, test_global_input_scales_need_every_expert
  - `vllm/models/hy_v4_flash/common/model.py` modified +28/-5 (33 lines); hunks: -24,7 +24,7; -116,12 +116,23 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, verify_loaded_parts
  - `vllm/models/hy_v4_flash/nvidia/attention.py` modified +13/-7 (20 lines); hunks: -24,6 +24,7; -78,10 +79,17 @@ def __init__(self, vllm_config, config, layer_idx, topk_indi...; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/hy_v4_flash/test_sm120_sink_gpu.py
@@ -0,0 +1,165 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""FlashSM120Impl's sparse MLA decode on the GPU against a softmax-with-sink reference.
+Contributed by hclsys in #68387; it fails when the learnable sink is dropped.
+"""
+import itertools
diff -- vllm/models/hy_v4_flash/nvidia/sm120.py
@@ -0,0 +1,116 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Hy4-flash sparse and sliding MLA through FlashInfer's SM120 kernels.
+Capability 12 (RTX 50, RTX PRO Blackwell, DGX Spark) has no FlashMLA. FlashInfer's
+SM120 sparse MLA decode kernel has the same layout Hy4-flash uses (latent 512 +
+rotary 64, packed fp8_ds_mla rows, top-k 512 and 2048) and takes a per-head sink;
diff -- tests/models/hy_v4_flash/test_sm120_sink.py
@@ -0,0 +1,85 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4_flash/test_sm120_sink_gpu.py` added +165/-0; `tests/models/hy_v4_flash/test_sm120_sink.py` added +85/-0
  - runtime: `vllm/models/hy_v4_flash/nvidia/sm120.py` added +116/-0; `vllm/models/hy_v4_flash/common/model.py` modified +28/-5; `vllm/models/hy_v4_flash/nvidia/attention.py` modified +13/-7; `vllm/models/hy_v4/nvidia/attention.py` modified +5/-0; `vllm/models/hy_v4/dfly_config.py` modified +3/-0; `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py` modified +9/-1
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4_flash/test_sm120_sink_gpu.py`, `tests/models/hy_v4_flash/test_sm120_sink.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70926 - [Bugfix][Hy4] Fix out-of-bounds M-RoPE read while capturing breakable CUDA graphs

- Link: https://github.com/vllm-project/vllm/pull/70926
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_hy_v4_mrope.py`, `vllm/models/hy_v4/common/mrope.py`; associated commits `a8dd4f53748a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +49/-1, 71 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_hy_v4_mrope.py` modified +38/-0 (38 lines); hunks: -119,6 +119,44 @@ def test_token_rope_rejects_stale_rows():; symbols: test_token_rope_rejects_stale_rows, test_token_rope_index_is_valid_while_capturing, touching `test_token_rope_rejects_stale_rows, test_token_rope_index_is_valid_while_capturing`; `vllm/models/hy_v4/common/mrope.py` modified +11/-1 (12 lines); hunks: -7,7 +7,10; -18,6 +21,13 @@ def _bind_token_rope(; symbols: _bind_token_rope, touching `_bind_token_rope`.
- Code diff details:
  - `tests/models/hy_v4/test_hy_v4_mrope.py` modified +38/-0 (38 lines); hunks: -119,6 +119,44 @@ def test_token_rope_rejects_stale_rows():; symbols: test_token_rope_rejects_stale_rows, test_token_rope_index_is_valid_while_capturing
  - `vllm/models/hy_v4/common/mrope.py` modified +11/-1 (12 lines); hunks: -7,7 +7,10; -18,6 +21,13 @@ def _bind_token_rope(; symbols: _bind_token_rope
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_hy_v4_mrope.py
@@ -119,6 +119,44 @@ def test_token_rope_rejects_stale_rows():
+@torch.inference_mode()
+def test_token_rope_index_is_valid_while_capturing():
+    """Eager indexers index the cos/sin rows by `rope_pos` while a breakable
+    cudagraph is captured, when the segment that builds it has not run: stale
+    graph-pool memory there is an out-of-bounds read."""
+    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
diff -- vllm/models/hy_v4/common/mrope.py
@@ -7,7 +7,10 @@
-from vllm.compilation.breakable_cudagraph import eager_break_during_capture
+from vllm.compilation.breakable_cudagraph import (
+    BreakableCUDAGraphCapture,
+    eager_break_during_capture,
+)
@@ -18,6 +21,13 @@ def _bind_token_rope(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_hy_v4_mrope.py` modified +38/-0
  - runtime: `vllm/models/hy_v4/common/mrope.py` modified +11/-1
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_hy_v4_mrope.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69861 - [Model][HY4 Flash] Load compressed-tensors W4A16 expert shape metadata

- Link: https://github.com/vllm-project/vllm/pull/69861
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4_flash/common/model.py`; associated commits `862adb7bb29e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +15/-3, 41 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4_flash/common/model.py` modified +15/-3 (18 lines); hunks: -24,7 +24,7; -104,6 +104,17 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/models/hy_v4_flash/common/model.py` modified +15/-3 (18 lines); hunks: -24,7 +24,7; -104,6 +104,17 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4_flash/common/model.py
@@ -24,7 +24,7 @@
-    r"(\.weight(?:_packed|_scale(?:_inv|_2)?)?|\.input_scale|_scale(?:_inv)?)?"
+    r"(\.weight(?:_packed|_scale(?:_inv|_2)?|_shape)?|\.input_scale|_scale(?:_inv)?)?"
@@ -104,6 +104,17 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+                is_shape = suffix == "_shape"
+                if is_shape and (
+                    expert_id is None
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4_flash/common/model.py` modified +15/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4_flash/common/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71603 - [Bugfix][Hy4] Fix PP buffer slicing for M-RoPE positions

- Link: https://github.com/vllm-project/vllm/pull/71603
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4/nvidia/model.py`; associated commits `407a5016b16c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +2/-2, 18 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/amd/model.py` modified +1/-1 (2 lines); hunks: -478,7 +478,7 @@ def forward(; symbols: forward, touching `forward`; `vllm/models/hy_v4/nvidia/model.py` modified +1/-1 (2 lines); hunks: -536,7 +536,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/hy_v4/amd/model.py` modified +1/-1 (2 lines); hunks: -478,7 +478,7 @@ def forward(; symbols: forward
  - `vllm/models/hy_v4/nvidia/model.py` modified +1/-1 (2 lines); hunks: -536,7 +536,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/amd/model.py
@@ -478,7 +478,7 @@ def forward(
-            buffers = {k: v[: positions.shape[0]] for k, v in self.pp_buffers.items()}
+            buffers = {k: v[: positions.shape[-1]] for k, v in self.pp_buffers.items()}
diff -- vllm/models/hy_v4/nvidia/model.py
@@ -536,7 +536,7 @@ def forward(
-            buffers = {k: v[: positions.shape[0]] for k, v in self.pp_buffers.items()}
+            buffers = {k: v[: positions.shape[-1]] for k, v in self.pp_buffers.items()}
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/amd/model.py` modified +1/-1; `vllm/models/hy_v4/nvidia/model.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70039 - [Perf][HY4 Flash] Support asynchronous prefetch for Engram lookups

- Link: https://github.com/vllm-project/vllm/pull/70039
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4_flash/common/engram.py`, `vllm/models/hy_v4_flash/common/engram_ops.py`, `vllm/models/hy_v4_flash/common/model.py`, `vllm/models/hy_v4_flash/nvidia/model.py`; associated commits `4b924cae38be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +114/-13, 217 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4_flash/common/engram.py` modified +76/-11 (87 lines); hunks: -330,7 +330,14 @@ class FlashEngram(nn.Module):; -360,6 +367,19 @@ def __init__(self, vllm_config, layout, layer_id, prefix):; symbols: FlashEngram, __init__, load_weight, touching `FlashEngram, __init__, load_weight`; `vllm/models/hy_v4_flash/common/model.py` modified +27/-1 (28 lines); hunks: -10,6 +10,7; -42,26 +43,51 @@ class HYV4FlashModelMixin(nn.Module):; symbols: HYV4FlashModelMixin, init_engram, prepare_engram_lookups, _record_part, touching `HYV4FlashModelMixin, init_engram, prepare_engram_lookups`; `vllm/models/hy_v4_flash/common/engram_ops.py` modified +8/-1 (9 lines); hunks: -56,6 +56,7 @@ def lookup_norm(; -71,6 +72,7 @@ def lookup_norm(; symbols: lookup_norm, touching `lookup_norm`; `vllm/models/hy_v4_flash/nvidia/model.py` modified +3/-0 (3 lines); hunks: -142,12 +142,15 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/hy_v4_flash/common/engram.py` modified +76/-11 (87 lines); hunks: -330,7 +330,14 @@ class FlashEngram(nn.Module):; -360,6 +367,19 @@ def __init__(self, vllm_config, layout, layer_id, prefix):; symbols: FlashEngram, __init__, load_weight
  - `vllm/models/hy_v4_flash/common/model.py` modified +27/-1 (28 lines); hunks: -10,6 +10,7; -42,26 +43,51 @@ class HYV4FlashModelMixin(nn.Module):; symbols: HYV4FlashModelMixin, init_engram, prepare_engram_lookups, _record_part
  - `vllm/models/hy_v4_flash/common/engram_ops.py` modified +8/-1 (9 lines); hunks: -56,6 +56,7 @@ def lookup_norm(; -71,6 +72,7 @@ def lookup_norm(; symbols: lookup_norm
  - `vllm/models/hy_v4_flash/nvidia/model.py` modified +3/-0 (3 lines); hunks: -142,12 +142,15 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4_flash/common/engram.py
@@ -330,7 +330,14 @@ class FlashEngram(nn.Module):
-    def __init__(self, vllm_config, layout, layer_id, prefix):
+    def __init__(
+        self,
+        vllm_config,
+        layout,
+        layer_id,
diff -- vllm/models/hy_v4_flash/common/model.py
@@ -10,6 +10,7 @@
+from vllm.compilation.breakable_cudagraph import eager_break_during_capture
@@ -42,26 +43,51 @@ class HYV4FlashModelMixin(nn.Module):
+        self.engram_prefetch_stream: torch.cuda.Stream | None = None
+            engram_config = vllm_config.engram_config
+            if engram_config is None:
+                raise ValueError("HYV4 Flash Engram requires an EngramConfig")
diff -- vllm/models/hy_v4_flash/common/engram_ops.py
@@ -56,6 +56,7 @@ def lookup_norm(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4_flash/common/engram.py` modified +76/-11; `vllm/models/hy_v4_flash/common/model.py` modified +27/-1; `vllm/models/hy_v4_flash/common/engram_ops.py` modified +8/-1; `vllm/models/hy_v4_flash/nvidia/model.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4_flash/common/engram.py`, `vllm/models/hy_v4_flash/common/model.py`, `vllm/models/hy_v4_flash/common/engram_ops.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71530 - [HiSparse][HY4 Flash] Fix fp8_ds_mla KV cache with HiSparse

- Link: https://github.com/vllm-project/vllm/pull/71530
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py`, `vllm/models/hy_v4_flash/nvidia/swa.py`; associated commits `096b1262a8ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +183/-21, 350 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py` modified +76/-2 (78 lines); hunks: -1,16 +1,31; -84,3 +99,62 @@ def test_flash_swa_layer_rejects_nvfp4_ds_mla(dist_init, defa...; symbols: test_flash_swa_layer_rejects_nvfp4_ds_mla, _hisparse_config, test_flash_fp8_route, test_flash_hisparse_fp8_rejects_spec_decode, touching `test_flash_swa_layer_rejects_nvfp4_ds_mla, _hisparse_config, test_flash_fp8_route`; `vllm/models/hy_v4_flash/nvidia/swa.py` modified +44/-4 (48 lines); hunks: -6,15 +6,40; -24,16 +49,31 @@ def get_varlen_cudagraph_max_query_len(cls, vllm_config, kv_...; symbols: FlashSparseImpl, _compute_fp8_mixed_batch, FlashSparseMetadataBuilder, get_varlen_cudagraph_max_query_len, touching `FlashSparseImpl, _compute_fp8_mixed_batch, FlashSparseMetadataBuilder`.
- Code diff details:
  - `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py` modified +76/-2 (78 lines); hunks: -1,16 +1,31; -84,3 +99,62 @@ def test_flash_swa_layer_rejects_nvfp4_ds_mla(dist_init, defa...; symbols: test_flash_swa_layer_rejects_nvfp4_ds_mla, _hisparse_config, test_flash_fp8_route, test_flash_hisparse_fp8_rejects_spec_decode
  - `vllm/models/hy_v4_flash/nvidia/swa.py` modified +44/-4 (48 lines); hunks: -6,15 +6,40; -24,16 +49,31 @@ def get_varlen_cudagraph_max_query_len(cls, vllm_config, kv_...; symbols: FlashSparseImpl, _compute_fp8_mixed_batch, FlashSparseMetadataBuilder, get_varlen_cudagraph_max_query_len
- Key code excerpts:

```diff
diff -- tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py
@@ -1,16 +1,31 @@
+from types import SimpleNamespace
-from vllm.config import CacheConfig, ModelConfig, VllmConfig, set_current_vllm_config
+from vllm.config import (
+    CacheConfig,
+    HiSparseConfig,
+    ModelConfig,
diff -- vllm/models/hy_v4_flash/nvidia/swa.py
@@ -6,15 +6,40 @@
+from vllm.config import VllmConfig
-from vllm.models.hy_v4.nvidia.flashmla_sparse import HYV4FlashMLASparseBackend
+from vllm.models.hy_v4.nvidia.flashmla_sparse import (
+    HYV4FlashMLASparseBackend,
+    HYV4FlashMLASparseImpl,
+)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py` modified +76/-2
  - runtime: `vllm/models/hy_v4_flash/nvidia/swa.py` modified +44/-4
- Risk and verification: The selected diff files include tests in `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #76153 - [HY4 Flash][EPLB] Support expert load balancing for HY4 Flash

- Link: https://github.com/vllm-project/vllm/pull/76153
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4_flash/test_sm120_sink.py`, `vllm/models/hy_v4_flash/amd/model.py`, `vllm/models/hy_v4_flash/common/model.py`, `vllm/models/hy_v4_flash/configs.py`, `vllm/models/hy_v4_flash/nvidia/model.py` and 6 files; associated commits `a1fb5e0685e9`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +69/-31, 190 patch lines available.

- `vllm/models/hy_v4_flash/common/model.py` modified +29/-23 (52 lines); hunks: -2,6 +2,7; -96,10 +97,9 @@ def _record_part(self, name: str, part: Any) -> None:; symbols: _record_part, load_weights, verify_loaded_parts
- `vllm/models/hy_v4_flash/nvidia/model.py` modified +18/-2 (20 lines); hunks: -10,7 +10,7; -183,7 +183,10 @@ def forward(; symbols: forward, HYV4FlashForCausalLM, get_mrope_input_positions, __init__
- `vllm/models/hy_v4_flash/configs.py` modified +9/-2 (11 lines); hunks: -258,8 +258,15 @@ def verify_parallel_config(self, parallel: "ParallelConfig"...; symbols: verify_parallel_config
- `tests/models/hy_v4_flash/test_sm120_sink.py` modified +3/-1 (4 lines); hunks: -62,7 +62,9 @@ def test_expert_weight_names_cover_modelopt_nvfp4(; symbols: test_expert_weight_names_cover_modelopt_nvfp4, _verify_input_scales
- `vllm/models/hy_v4_flash/amd/model.py` modified +3/-0 (3 lines); hunks: -138,5 +138,8 @@ class HYV4FlashForCausalLM( # unref: ignore[unused-class]; symbols: HYV4FlashForCausalLM, __init__
- `vllm/models/hy_v4_flash/nvidia/moe.py` modified +1/-0 (1 lines); hunks: -111,6 +111,7 @@ def __init__(; symbols: __init__

```diff
diff -- vllm/models/hy_v4_flash/common/model.py
@@ -2,6 +2,7 @@
+from collections import defaultdict
@@ -96,10 +97,9 @@ def _record_part(self, name: str, part: Any) -> None:
-        expert_mapping = {
-            weight_name: (param_name, expert_id, shard)
-            for param_name, weight_name, expert_id, shard in self.get_expert_mapping()
-        }
diff -- vllm/models/hy_v4_flash/nvidia/model.py
@@ -10,7 +10,7 @@
-from vllm.model_executor.models.interfaces import SupportsMRoPE
+from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsMRoPE
@@ -183,7 +183,10 @@ def forward(
-class HYV4FlashForCausalLM(HYV4FlashForCausalLMMixin, HYV4ForCausalLM, SupportsMRoPE):
+class HYV4FlashForCausalLM(
+    HYV4FlashForCausalLMMixin, HYV4ForCausalLM, SupportsMRoPE, MixtureOfExperts
diff -- vllm/models/hy_v4_flash/configs.py
@@ -258,8 +258,15 @@ def verify_parallel_config(self, parallel: "ParallelConfig") -> None:
```

### PR #77117 - [Spec Decode][HY4] Enable adaptive verification for HY4 DFly

- Link: https://github.com/vllm-project/vllm/pull/77117
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py`, `vllm/models/hy_v4/dfly_config.py`, `vllm/models/hy_v4/nvidia/flashmla_sparse.py`; associated commits `3392ed8b167c`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +77/-15, 188 patch lines available.

- `vllm/models/hy_v4/nvidia/flashmla_sparse.py` modified +38/-3 (41 lines); hunks: -25,14 +25,20; -49,6 +55,14; symbols: HYV4FlashMLASparseMetadataBuilder, get_varlen_cudagraph_max_query_len, HYV4FlashMLASparseImpl, _compute_fp8_mixed_batch
- `tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py` modified +1/-0 (1 lines); hunks: -109,6 +109,7 @@ def _hisparse_config(; symbols: _hisparse_config
- `vllm/models/hy_v4/dfly_config.py` modified +1/-0 (1 lines); hunks: -198,6 +198,7 @@ class HYV4DFlySpeculatorConfig(DFlySpeculatorConfig):; symbols: HYV4DFlySpeculatorConfig, derive_draft_hf_config

```diff
diff -- vllm/models/hy_v4/nvidia/flashmla_sparse.py
@@ -25,14 +25,20 @@
-from vllm.config import get_current_vllm_config
+from vllm.config import (
+    VllmConfig,
+    get_current_vllm_config,
+    get_current_vllm_config_or_none,
+)
diff -- tests/models/hy_v4/test_flash_swa_kv_cache_dtype.py
@@ -109,6 +109,7 @@ def _hisparse_config(
+        speculative_config=None,
diff -- vllm/models/hy_v4/dfly_config.py
@@ -198,6 +198,7 @@ class HYV4DFlySpeculatorConfig(DFlySpeculatorConfig):
+    supports_adaptive_verification = True
```

### PR #77372 - [Recipe] Add HY4.1 Flash

- Link: https://github.com/vllm-project/vllm/pull/77372
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/tencent/Hy4.1-flash.yaml`; associated commits `f9b29c55b5b2`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +166/-0, 167 patch lines available.

- `recipes/models/tencent/Hy4.1-flash.yaml` added +166/-0 (166 lines); hunks: -0,0 +1,166

```diff
diff -- recipes/models/tencent/Hy4.1-flash.yaml
@@ -0,0 +1,166 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "HY4.1-Flash"
+  slug: "hy4.1-flash"
+  provider: "Hunyuan (Tencent)"
+  description: "Tencent HY4.1 Flash multimodal MoE — 220B total (including 63.5B of Engram embeddings) / 12B active, 1M context, DFly speculative decoding"
```

### PR #77374 - [Model] Support HY4.1 Flash

- Link: https://github.com/vllm-project/vllm/pull/77374
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/hy_v4/test_dfly_config.py`, `tests/models/hy_v4_flash/test_sm120_sink.py`, `vllm/models/hy_v4/amd/dfly.py`, `vllm/models/hy_v4/common/dfly_speculator.py`, `vllm/models/hy_v4/dfly_config.py` and 8 files; associated commits `a8a0566cc622`
- Generated inventory (not a manual audit): GitHub files API, 13 files, +1001/-186, 1786 patch lines available.

- `vllm/models/hy_v4/nvidia/dfly.py` modified +271/-27 (298 lines); hunks: -1,6 +1,6; -14,6 +14,7; symbols: _flatten_config_groups, HYV4DFlyQuantizationConfig, for_model, get_scheme_dict
- `vllm/models/hy_v4/amd/dfly.py` modified +144/-96 (240 lines); hunks: -1,6 +1,6; -11,13 +11,7; symbols: HYV4DFlyQuantizationConfig, for_model, get_scheme_dict, HYV4DFlyFusion
- `vllm/models/hy_v4/common/dfly_speculator.py` modified +132/-26 (158 lines); hunks: -66,11 +66,15 @@ def __init__(; -83,19 +87,55 @@ def forward(; symbols: __init__, forward, load_draft_model
- `vllm/models/hy_v4/dfly_config.py` modified +148/-10 (158 lines); hunks: -1,18 +1,55; -111,6 +148,7 @@ def _derive_dfly_config(; symbols: _dfly_tensor_shape, _validate_checkpoint_quantization, _derive_dfly_config
- `tests/models/hy_v4/test_dfly_config.py` modified +104/-0 (104 lines); hunks: -106,3 +106,107 @@ def test_hyv4_dfly_rocm_kv_cache_dtypes(monkeypatch, confi...; symbols: test_hyv4_dfly_rocm_kv_cache_dtypes, _write_minimal_safetensors, test_hyv4_dfly_config_legacy_and_v2_derivation
- `tests/models/hy_v4_flash/test_sm120_sink.py` modified +67/-1 (68 lines); hunks: -6,8 +6,14; -49,6 +55,30 @@ def test_sm120_flash_backends_apply_sinks_under_the_shared_na...; symbols: test_sm120_flash_backends_apply_sinks_under_the_shared_name, test_expert_weight_names_cover_modelopt_nvfp4, test_weight_loading_session_exempts_unused_w4a8_weight_shape, _DummyExperts
- `vllm/models/hy_v4_flash/common/model.py` modified +15/-2 (17 lines); hunks: -26,7 +26,8; -317,8 +318,18 @@ def weight_loading_session(self):; symbols: weight_loading_session, _target_weights
- `vllm/models/hy_v4_flash/dfly_config.py` modified +4/-2 (6 lines); hunks: -20,8 +20,10 @@ def verify_target_parallel_config(cls, spec):; symbols: verify_target_parallel_config, derive_draft_hf_config

```diff
diff -- vllm/models/hy_v4/nvidia/dfly.py
@@ -1,6 +1,6 @@
-from collections.abc import Iterable, Iterator
+from collections.abc import Iterable, Iterator, Mapping
@@ -14,6 +14,7 @@
+    ColumnParallelLinear,
@@ -33,6 +34,7 @@
+from vllm.model_executor.parameter import BlockQuantScaleParameter
diff -- vllm/models/hy_v4/amd/dfly.py
@@ -1,6 +1,6 @@
-from collections.abc import Iterable, Iterator
+from collections.abc import Iterable, Iterator, Mapping
@@ -11,13 +11,7 @@
-from vllm.model_executor.layers.activation import SiluAndMul
-from vllm.model_executor.layers.linear import (
-    MergedColumnParallelLinear,
diff -- vllm/models/hy_v4/common/dfly_speculator.py
@@ -66,11 +66,15 @@ def __init__(
```

### PR #77419 - [EPLB][HY4] Enable EPLB for HY4

- Link: https://github.com/vllm-project/vllm/pull/77419
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/amd/model.py`, `vllm/models/hy_v4/nvidia/model.py`; associated commits `12150f6a57ce`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +31/-8, 98 patch lines available.

- `vllm/models/hy_v4/nvidia/model.py` modified +27/-8 (35 lines); hunks: -37,6 +37,7; -47,7 +48,11; symbols: __init__, load_fused_expert_weights, load_weights, HYV4ForCausalLM
- `vllm/models/hy_v4/amd/model.py` modified +4/-0 (4 lines); hunks: -625,6 +625,10 @@ class HYV4ForCausalLM(nn.Module, SupportsPP, SupportsLoRA):; symbols: HYV4ForCausalLM, __init__

```diff
diff -- vllm/models/hy_v4/nvidia/model.py
@@ -37,6 +37,7 @@
+from vllm.distributed.eplb.eplb_state import EplbState
@@ -47,7 +48,11 @@
-from vllm.model_executor.models.interfaces import SupportsLoRA, SupportsPP
+from vllm.model_executor.models.interfaces import (
+    MixtureOfExperts,
+    SupportsLoRA,
diff -- vllm/models/hy_v4/amd/model.py
@@ -625,6 +625,10 @@ class HYV4ForCausalLM(nn.Module, SupportsPP, SupportsLoRA):
+        # TODO: Enable HYV4 EPLB on ROCm after integration and validation
+        # on AMD hardware.
+        if vllm_config.parallel_config.enable_eplb:
+            raise NotImplementedError("HYV4 EPLB is not supported on ROCm.")
```

### PR #77505 - [HY4/Flash][Elastic EP] Support Elastic EP for HY4 & HY4 Flash

- Link: https://github.com/vllm-project/vllm/pull/77505
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/hy_v4/nvidia/model.py`, `vllm/models/hy_v4_flash/configs.py`, `vllm/models/hy_v4_flash/nvidia/model.py`; associated commits `94fa0938eedf`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +54/-54, 234 patch lines available.

- `vllm/models/hy_v4_flash/configs.py` modified +10/-15 (25 lines); hunks: -260,13 +260,6 @@ def verify_parallel_config(self, parallel: "ParallelConfig"...; -288,25 +281,27 @@ def verify_parallel_config(self, parallel: "ParallelConfig...; symbols: verify_parallel_config
- `vllm/models/hy_v4_flash/nvidia/model.py` modified +2/-14 (16 lines); hunks: -10,7 +10,7; -183,9 +183,7 @@ def forward(; symbols: forward, HYV4FlashForCausalLM, __init__
- `vllm/models/hy_v4/nvidia/model.py` modified +12/-2 (14 lines); hunks: -463,6 +463,8 @@ def update_physical_experts_metadata(; -700,8 +702,6 @@ class HYV4ForCausalLM(nn.Module, SupportsPP, SupportsLoRA, M...; symbols: update_physical_experts_metadata, HYV4ForCausalLM, __init__

```diff
diff -- vllm/models/hy_v4_flash/configs.py
@@ -260,13 +260,6 @@ def verify_parallel_config(self, parallel: "ParallelConfig") -> None:
-        if parallel.enable_eplb and (
-            parallel.enable_elastic_ep
-            or parallel.eplb_config.initial_placement is not None
-        ):
-            raise ValueError(
-                "HYV4 Flash EPLB requires fixed ranks and default expert placement"
diff -- vllm/models/hy_v4_flash/nvidia/model.py
@@ -10,7 +10,7 @@
-from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsMRoPE
+from vllm.model_executor.models.interfaces import SupportsMRoPE
@@ -183,9 +183,7 @@ def forward(
-class HYV4FlashForCausalLM(
-    HYV4FlashForCausalLMMixin, HYV4ForCausalLM, SupportsMRoPE, MixtureOfExperts
-):
diff -- vllm/models/hy_v4/nvidia/model.py
@@ -463,6 +463,8 @@ def update_physical_experts_metadata(
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
