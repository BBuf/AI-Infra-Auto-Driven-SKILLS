# vLLM Step5 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/stepfun-ai/Step-5-Preview.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#67071](https://github.com/vllm-project/vllm/pull/67071), [#67443](https://github.com/vllm-project/vllm/pull/67443), [#72808](https://github.com/vllm-project/vllm/pull/72808) |
| `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#71798](https://github.com/vllm-project/vllm/pull/71798), [#71799](https://github.com/vllm-project/vllm/pull/71799) |
| `rust/src/chat/tests/templates/step5_vl.jinja` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `rust/src/parser/src/tool/step5.rs` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#62874](https://github.com/vllm-project/vllm/pull/62874), [#71578](https://github.com/vllm-project/vllm/pull/71578), [#71798](https://github.com/vllm-project/vllm/pull/71798), [#72173](https://github.com/vllm-project/vllm/pull/72173), [#74873](https://github.com/vllm-project/vllm/pull/74873) |
| `tests/config/test_step5_mtp_config.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `tests/models/step5/__init__.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `tests/models/step5/test_amd_csa_indexer_scores.py` | [#65410](https://github.com/vllm-project/vllm/pull/65410) |
| `tests/models/step5/test_amd_csa_metadata.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `tests/models/step5/test_amd_csa_paged.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#64836](https://github.com/vllm-project/vllm/pull/64836), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `tests/models/step5/test_amd_csa_warmup.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `tests/models/step5/test_amd_model.py` | [#64836](https://github.com/vllm-project/vllm/pull/64836) |
| `tests/models/step5/test_csa_tail_ring_block_size.py` | [#61452](https://github.com/vllm-project/vllm/pull/61452), [#65153](https://github.com/vllm-project/vllm/pull/65153), [#65910](https://github.com/vllm-project/vllm/pull/65910), [#69031](https://github.com/vllm-project/vllm/pull/69031) |
| `tests/models/step5/test_mtp_config.py` | [#66000](https://github.com/vllm-project/vllm/pull/66000) |
| `tests/models/step5/test_prims_ts_attention.py` | [#62550](https://github.com/vllm-project/vllm/pull/62550), [#68129](https://github.com/vllm-project/vllm/pull/68129) |
| `tests/models/step5/test_strided_summary_cache.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `tests/models/step5/test_warmup_dispatch.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/model_executor/warmup/step5_dsa_warmup.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#63373](https://github.com/vllm-project/vllm/pull/63373), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#65270](https://github.com/vllm-project/vllm/pull/65270) |
| `vllm/models/step5/__init__.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/amd/__init__.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/amd/checks.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/amd/csa_attention.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#65410](https://github.com/vllm-project/vllm/pull/65410) |
| `vllm/models/step5/amd/csa_cache.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/amd/model.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#64833](https://github.com/vllm-project/vllm/pull/64833), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#67533](https://github.com/vllm-project/vllm/pull/67533), [#77097](https://github.com/vllm-project/vllm/pull/77097) |
| `vllm/models/step5/amd/mtp.py` | [#49459](https://github.com/vllm-project/vllm/pull/49459), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#77097](https://github.com/vllm-project/vllm/pull/77097) |
| `vllm/models/step5/amd/ops/__init__.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/amd/ops/csa_paged.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#65599](https://github.com/vllm-project/vllm/pull/65599) |
| `vllm/models/step5/amd/ops/indexer_scores.py` | [#65410](https://github.com/vllm-project/vllm/pull/65410) |
| `vllm/models/step5/amd/vl.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/amd/warmup.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/common/__init__.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/common/config.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#67297](https://github.com/vllm-project/vllm/pull/67297) |
| `vllm/models/step5/common/csa_tail_ring.py` | [#61452](https://github.com/vllm-project/vllm/pull/61452), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#65153](https://github.com/vllm-project/vllm/pull/65153), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/step5/common/ops/__init__.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/common/ops/indexer_norm_rope.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837) |
| `vllm/models/step5/common/ops/prefill_indexer_metadata.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#62550](https://github.com/vllm-project/vllm/pull/62550) |
| `vllm/models/step5/common/ops/sparse_decode_attention.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/step5/common/ops/sparse_indexer.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#62550](https://github.com/vllm-project/vllm/pull/62550), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/step5/common/ops/sparse_indexer_scores.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/step5/common/ops/summary_update.py` | [#61837](https://github.com/vllm-project/vllm/pull/61837), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/step5/common/sparse_summary_cache.py` | [#61452](https://github.com/vllm-project/vllm/pull/61452), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/step5/nvidia/__init__.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `vllm/models/step5/nvidia/flashinfer_sparse.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#62550](https://github.com/vllm-project/vllm/pull/62550), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/step5/nvidia/layernorm.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `vllm/models/step5/nvidia/mega_moe.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#65504](https://github.com/vllm-project/vllm/pull/65504) |
| `vllm/models/step5/nvidia/model.py` | [#49459](https://github.com/vllm-project/vllm/pull/49459), [#61727](https://github.com/vllm-project/vllm/pull/61727), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#62498](https://github.com/vllm-project/vllm/pull/62498), [#62550](https://github.com/vllm-project/vllm/pull/62550), [#63147](https://github.com/vllm-project/vllm/pull/63147), [#63496](https://github.com/vllm-project/vllm/pull/63496), [#63752](https://github.com/vllm-project/vllm/pull/63752), [#65504](https://github.com/vllm-project/vllm/pull/65504), [#65755](https://github.com/vllm-project/vllm/pull/65755), [#67533](https://github.com/vllm-project/vllm/pull/67533), [#68006](https://github.com/vllm-project/vllm/pull/68006), ... (17 total) |
| `vllm/models/step5/nvidia/mtp.py` | [#49459](https://github.com/vllm-project/vllm/pull/49459), [#61727](https://github.com/vllm-project/vllm/pull/61727), [#66000](https://github.com/vllm-project/vllm/pull/66000), [#77097](https://github.com/vllm-project/vllm/pull/77097) |
| `vllm/models/step5/nvidia/ops/__init__.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `vllm/models/step5/nvidia/ops/add.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `vllm/models/step5/nvidia/ops/attention_gate.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#62550](https://github.com/vllm-project/vllm/pull/62550) |
| `vllm/models/step5/nvidia/ops/mtp_norm.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `vllm/models/step5/nvidia/ops/qkv_indexer_norm_rope.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#62550](https://github.com/vllm-project/vllm/pull/62550) |
| `vllm/models/step5/nvidia/ops/rms_norm.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `vllm/models/step5/nvidia/ops/sparse_prefill.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `vllm/models/step5/nvidia/ops/sparse_prefill_pages.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/step5/nvidia/ops/swa_decode.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/step5/nvidia/prims_ts.py` | [#62550](https://github.com/vllm-project/vllm/pull/62550), [#68129](https://github.com/vllm-project/vllm/pull/68129) |
| `vllm/models/step5/nvidia/sparse_attention.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#61837](https://github.com/vllm-project/vllm/pull/61837), [#62550](https://github.com/vllm-project/vllm/pull/62550), [#62593](https://github.com/vllm-project/vllm/pull/62593), [#63147](https://github.com/vllm-project/vllm/pull/63147), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#68129](https://github.com/vllm-project/vllm/pull/68129) |
| `vllm/models/step5/nvidia/vl.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#62498](https://github.com/vllm-project/vllm/pull/62498) |
| `vllm/tool_parsers/step5_tool_parser.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727) |
| `vllm/transformers_utils/configs/step5.py` | [#61727](https://github.com/vllm-project/vllm/pull/61727), [#67533](https://github.com/vllm-project/vllm/pull/67533) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 41
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 42
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/stepfun-ai/Step-5-Preview.yaml` |
| 2026-10-19 | [#61727](https://github.com/vllm-project/vllm/pull/61727) | merged | Add Step-5 Preview support | `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/nvidia/sparse_attention.py`, `vllm/models/step5/nvidia/mega_moe.py` |
| 2026-10-20 | [#62593](https://github.com/vllm-project/vllm/pull/62593) | merged | [Misc] Fix pre-commit failure on main from conflicts between pluggable KV cache and Step5 | `vllm/models/step5/nvidia/sparse_attention.py` |
| 2026-10-21 | [#62498](https://github.com/vllm-project/vllm/pull/62498) | merged | [LoRA][Step5] Support LoRA for Step5 | `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/nvidia/vl.py` |
| 2026-10-22 | [#62874](https://github.com/vllm-project/vllm/pull/62874) | merged | [Rust Frontend] Pass attributed deltas and the tokenizer to tool parsers | `rust/src/parser/src/tool/step5.rs` |
| 2026-10-22 | [#63147](https://github.com/vllm-project/vllm/pull/63147) | merged | [Bugfix] Add SM100 support for Step-5-Preview | `vllm/models/step5/nvidia/sparse_attention.py`, `vllm/models/step5/nvidia/model.py` |
| 2026-10-25 | [#63496](https://github.com/vllm-project/vllm/pull/63496) | merged | [LoRA] Reject incompatible MegaMoE backends during config validation | `vllm/models/step5/nvidia/model.py` |
| 2026-10-31 | [#61837](https://github.com/vllm-project/vllm/pull/61837) | merged | [ROCm][Model] Step-5-Preview support on ROCm | `vllm/models/step5/amd/model.py`, `tests/models/step5/test_amd_csa_paged.py`, `vllm/models/step5/amd/mtp.py` |
| 2026-11-02 | [#64833](https://github.com/vllm-project/vllm/pull/64833) | merged | [ROCm][Step5] Require CDNA3 or newer for the sparse attention layers | `vllm/models/step5/amd/model.py` |
| 2026-11-03 | [#65153](https://github.com/vllm-project/vllm/pull/65153) | merged | [Bugfix][Step5] Size the KV block to the CSA tail ring | `tests/models/step5/test_csa_tail_ring_block_size.py`, `vllm/models/step5/common/csa_tail_ring.py` |
| 2026-11-04 | [#65504](https://github.com/vllm-project/vllm/pull/65504) | merged | [Step5] Allow MegaMoE with pipeline parallelism | `vllm/models/step5/nvidia/mega_moe.py`, `vllm/models/step5/nvidia/model.py` |
| 2026-11-04 | [#64836](https://github.com/vllm-project/vllm/pull/64836) | merged | [ROCm][Step5] Exercise the real CSA decode and engine paths in tests | `tests/models/step5/test_amd_model.py`, `tests/models/step5/test_amd_csa_paged.py` |
| 2026-11-04 | [#63752](https://github.com/vllm-project/vllm/pull/63752) | merged | [Bugfix][Model Loader] Reject stacked weights that received only some shards | `vllm/models/step5/nvidia/model.py` |
| 2026-11-05 | [#65910](https://github.com/vllm-project/vllm/pull/65910) | merged | [CI][Step5] Pin the starting block size in the CSA tail ring test | `tests/models/step5/test_csa_tail_ring_block_size.py` |
| 2026-11-06 | [#65599](https://github.com/vllm-project/vllm/pull/65599) | merged | [ROCm][Step5] Use one warp for CSA prefill sparse attention on CDNA3/CDNA4 | `vllm/models/step5/amd/ops/csa_paged.py` |
| 2026-11-06 | [#65270](https://github.com/vllm-project/vllm/pull/65270) | merged | [MRV2][Spec Decode] Fix mixed draft-model warmup token budget | `vllm/model_executor/warmup/step5_dsa_warmup.py` |
| 2026-11-07 | [#49459](https://github.com/vllm-project/vllm/pull/49459) | merged | [Model Loader] Remove per-load completeness checks | `vllm/models/hy_v4/nvidia/mtp.py`, `vllm/models/minimax_m3/amd/mtp.py`, `vllm/models/minimax_m3/nvidia/mtp.py` |
| 2026-11-07 | [#66000](https://github.com/vllm-project/vllm/pull/66000) | merged | [Bugfix][Step5][Spec Decode] Skip VllmConfig re-validation for the MTP draft config | `tests/models/step5/test_mtp_config.py`, `vllm/models/step5/nvidia/mtp.py` |
| 2026-11-07 | [#63373](https://github.com/vllm-project/vllm/pull/63373) | merged | [Core] Remove Model Runner V1 | `vllm/model_executor/warmup/step5_dsa_warmup.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/models/minimax_m3/amd/model.py`, `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/model.py`, `vllm/models/minimax_m3/nvidia/model.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-11 | [#65755](https://github.com/vllm-project/vllm/pull/65755) | merged | [Bugfix][Step5] Fix FP32 residual truncation at pipeline boundaries | `vllm/models/step5/nvidia/model.py` |
| 2026-11-12 | [#67071](https://github.com/vllm-project/vllm/pull/67071) | merged | [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases | `recipes/models/stepfun-ai/Step-5-Preview.yaml`, `vllm/entrypoints/llm.py`, `vllm/config/cache.py` |
| 2026-11-13 | [#61452](https://github.com/vllm-project/vllm/pull/61452) | merged | [Core][KV Cache] Move KV cache allocation policy out of KVCacheSpecs (RFC #42449 part 2) | `tests/models/step5/test_csa_tail_ring_block_size.py`, `vllm/models/step5/common/csa_tail_ring.py`, `vllm/models/step5/common/sparse_summary_cache.py` |
| 2026-11-13 | [#67533](https://github.com/vllm-project/vllm/pull/67533) | merged | [Chore] Remove deprecated `rope_scaling` usage and forbid it in pre-commit | `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/amd/model.py`, `vllm/transformers_utils/configs/step5.py` |
| 2026-11-14 | [#67297](https://github.com/vllm-project/vllm/pull/67297) | merged | [Perf] Use `slots=True` on all internal dataclasses | `vllm/model_executor/layers/fused_moe/config.py`, `vllm/model_executor/layers/quantization/turboquant/config.py`, `vllm/models/minimax_m3/amd/mono/config.py` |
| 2026-11-16 | [#62550](https://github.com/vllm-project/vllm/pull/62550) | merged | [Model] Add opt-in PrimTS attention for Step5 on Blackwell | `vllm/models/step5/nvidia/prims_ts.py`, `vllm/models/step5/nvidia/sparse_attention.py`, `tests/models/step5/test_prims_ts_attention.py` |
| 2026-11-19 | [#68129](https://github.com/vllm-project/vllm/pull/68129) | merged | [Perf][Step5] Keep PrimTS SWA verify batches on the decode plan | `tests/models/step5/test_prims_ts_attention.py`, `vllm/models/step5/nvidia/prims_ts.py`, `vllm/models/step5/nvidia/sparse_attention.py` |
| 2026-11-20 | [#68006](https://github.com/vllm-project/vllm/pull/68006) | merged | [Refactor] Use `FULL` instead of `NONE` during MR V2 full-graph capture | `vllm/models/step5/nvidia/model.py` |
| 2026-11-23 | [#67443](https://github.com/vllm-project/vllm/pull/67443) | merged | [Docs][ROCm] Add Step-5-Preview recipe for MI325X and MI355X | `recipes/models/stepfun-ai/Step-5-Preview.yaml` |
| 2026-12-03 | [#71578](https://github.com/vllm-project/vllm/pull/71578) | merged | [Rust Frontend] Match Qwen3 Coder tool-call wrappers by token identity | `rust/src/parser/src/tool/step5.rs` |
| 2026-12-04 | [#71798](https://github.com/vllm-project/vllm/pull/71798) | merged | [Rust Frontend] Force Qwen Coder family tool-call markers as tokens in the output grammar | `rust/src/chat/tests/grammar_replay/Step-5-Preview.json`, `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt`, `rust/src/parser/src/tool/step5.rs` |
| 2026-12-04 | [#71799](https://github.com/vllm-project/vllm/pull/71799) | merged | [Rust Frontend] Match delimited reasoning delimiters as tokens in the output grammar | `rust/src/chat/tests/grammar_replay/Step-5-Preview.json`, `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt`, `rust/src/parser/src/reasoning/delimited.rs` |
| 2026-12-06 | [#72092](https://github.com/vllm-project/vllm/pull/72092) | merged | [Refactor][Models] Remove dead code from modeling files | `vllm/models/deepseek_v4/cpu/model.py`, `vllm/models/inkling/amd/model.py`, `vllm/models/inkling/nvidia/model.py` |
| 2026-12-07 | [#72173](https://github.com/vllm-project/vllm/pull/72173) | merged | [Rust Frontend] Select parsers through a `ModelRegistry` | `rust/src/parser/src/tool/step5.rs`, `rust/src/chat/src/parser/reasoning/mod.rs`, `rust/src/chat/src/parser/reasoning/tests.rs` |
| 2026-12-08 | [#65410](https://github.com/vllm-project/vllm/pull/65410) | merged | [ROCm][Step5] Give the CSA prefill indexer its own ROCm kernel, with native fnuz FP8 MFMA on gfx942 | `vllm/models/step5/amd/ops/indexer_scores.py`, `tests/models/step5/test_amd_csa_indexer_scores.py`, `vllm/models/step5/amd/csa_attention.py` |
| 2026-12-08 | [#72131](https://github.com/vllm-project/vllm/pull/72131) | merged | [PP] Send sequence-parallel shards between stages for DeepSeek-V3.2/V4/V4.1, MiniMax-M3 and Step5 | `vllm/models/minimax_m3/nvidia/model.py`, `vllm/models/step5/nvidia/model.py`, `vllm/models/deepseek_v32/nvidia/model.py` |
| 2026-12-15 | [#69031](https://github.com/vllm-project/vllm/pull/69031) | merged | [Quantization][KV Cache] support NVFP4 KV cache for full attention + FP8 for sliding-window layers | `tests/models/step5/test_csa_tail_ring_block_size.py`, `vllm/model_executor/layers/attention/attention.py`, `vllm/model_executor/warmup/flashinfer_autotune_cache.py` |
| 2026-12-15 | [#72808](https://github.com/vllm-project/vllm/pull/72808) | merged | [KV Connector] Support LMCacheMPConnector for Step5 Preview | `vllm/models/step5/nvidia/model.py`, `recipes/models/stepfun-ai/Step-5-Preview.yaml` |
| 2026-12-16 | [#74234](https://github.com/vllm-project/vllm/pull/74234) | merged | [LoRA][Model Loader] Reload LoRA-wrapped models by checkpoint names | `vllm/models/glm5next/common/model.py`, `vllm/models/deepseek_v4/nvidia/model.py`, `vllm/models/deepseek_v4/xpu/model.py` |
| 2026-12-18 | [#74873](https://github.com/vllm-project/vllm/pull/74873) | merged | [Rust Frontend] Carry `DecodedText` through the tool and unified parsers | `rust/src/parser/src/tool/step5.rs`, `rust/src/tokenizer/src/incremental/attribution.rs`, `rust/src/tokenizer/src/incremental/attribution/tests.rs` |
| 2026-12-24 | [#77097](https://github.com/vllm-project/vllm/pull/77097) | merged | [Model] Pass embed_tokens prefix to VocabParallelEmbedding across models and MTP heads | `vllm/models/step5/amd/model.py`, `vllm/models/step5/amd/mtp.py`, `vllm/model_executor/models/ernie_mtp.py` |

## Per-PR Diff Audit Cards

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/stepfun-ai/Step-5-Preview.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/stepfun-ai/Step-5-Preview.yaml` added +211/-0 (211 lines); hunks: -0,0 +1,211.
- Code diff details:
  - `recipes/models/stepfun-ai/Step-5-Preview.yaml` added +211/-0 (211 lines); hunks: -0,0 +1,211
- Key code excerpts:

```diff
diff -- recipes/models/stepfun-ai/Step-5-Preview.yaml
@@ -0,0 +1,211 @@
+meta:
+  title: "Step-5-Preview"
+  slug: "step-5-preview"
+  provider: "StepFun"
+  description: "Multimodal MoE with hybrid sparse/sliding-window attention, a 1M-token context window, and MTP."
+  date_added: 2026-10-15
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/stepfun-ai/Step-5-Preview.yaml` added +211/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/stepfun-ai/Step-5-Preview.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #61727 - Add Step-5 Preview support

- Link: https://github.com/vllm-project/vllm/pull/61727
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/tests/grammar_replay/Step-5-Preview.json`, `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt`, `rust/src/chat/tests/templates/step5_vl.jinja`, `rust/src/parser/src/tool/step5.rs`, `tests/models/step5/__init__.py` and 27 files; associated commits `dde9aca41cd3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 80 files, +12579/-65, 13289 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/model.py` added +2446/-0 (2446 lines); hunks: -0,0 +1,2446; symbols: _can_fuse_decode_aux, _is_uniform_verify, step5_dsa_attention_with_output, step5_swa_attention_with_output, touching `_can_fuse_decode_aux, _is_uniform_verify, step5_dsa_attention_with_output`; `vllm/models/step5/nvidia/sparse_attention.py` added +910/-0 (910 lines); hunks: -0,0 +1,910; symbols: _PrefillLayout, _upload, _num_sms, _shared_adapter, touching `_PrefillLayout, _upload, _num_sms`; `vllm/models/step5/nvidia/mega_moe.py` added +521/-0 (521 lines); hunks: -0,0 +1,521; symbols: _BufferPool, __init__, make_buffer, get, touching `_BufferPool, __init__, make_buffer`; `vllm/models/step5/nvidia/mtp.py` added +443/-0 (443 lines); hunks: -0,0 +1,443; symbols: _get_mtp_vllm_config, _get_mtp_config, _build_mtp_norm, Step5MTPSharedHead, touching `_get_mtp_vllm_config, _get_mtp_config, _build_mtp_norm`.
- Code diff details:
  - `vllm/models/step5/nvidia/model.py` added +2446/-0 (2446 lines); hunks: -0,0 +1,2446; symbols: _can_fuse_decode_aux, _is_uniform_verify, step5_dsa_attention_with_output, step5_swa_attention_with_output
  - `vllm/models/step5/nvidia/sparse_attention.py` added +910/-0 (910 lines); hunks: -0,0 +1,910; symbols: _PrefillLayout, _upload, _num_sms, _shared_adapter
  - `vllm/models/step5/nvidia/mega_moe.py` added +521/-0 (521 lines); hunks: -0,0 +1,521; symbols: _BufferPool, __init__, make_buffer, get
  - `vllm/models/step5/nvidia/mtp.py` added +443/-0 (443 lines); hunks: -0,0 +1,443; symbols: _get_mtp_vllm_config, _get_mtp_config, _build_mtp_norm, Step5MTPSharedHead
  - `vllm/models/step5/nvidia/flashinfer_sparse.py` added +430/-0 (430 lines); hunks: -0,0 +1,430; symbols: _direct_sparse_decode, Step5FlashInferSparse, __init__, prepare_prefill_attention
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/model.py
@@ -0,0 +1,2446 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inference-only Step5 model."""
+import copy
+import typing
+from collections.abc import Iterable
diff -- vllm/models/step5/nvidia/sparse_attention.py
@@ -0,0 +1,910 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Hopper and B300 sparse attention using FlashInfer and Triton."""
+import functools
+from dataclasses import replace
+from typing import Any, ClassVar, NamedTuple, cast
diff -- vllm/models/step5/nvidia/mega_moe.py
@@ -0,0 +1,521 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/model.py` added +2446/-0; `vllm/models/step5/nvidia/sparse_attention.py` added +910/-0; `vllm/models/step5/nvidia/mega_moe.py` added +521/-0; `vllm/models/step5/nvidia/mtp.py` added +443/-0; `vllm/models/step5/nvidia/flashinfer_sparse.py` added +430/-0; `vllm/models/step5/nvidia/ops/qkv_indexer_norm_rope.py` added +393/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/nvidia/sparse_attention.py`, `vllm/models/step5/nvidia/mega_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62593 - [Misc] Fix pre-commit failure on main from conflicts between pluggable KV cache and Step5

- Link: https://github.com/vllm-project/vllm/pull/62593
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/sparse_attention.py`; associated commits `143ee3b4c9eb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-4, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/sparse_attention.py` modified +3/-4 (7 lines); hunks: -13,14 +13,13; -145,7 +144,7 @@ def _validate_step5_dsa_attention_contract(; symbols: _validate_step5_dsa_attention_contract, _plan_prefill, touching `_validate_step5_dsa_attention_contract, _plan_prefill`.
- Code diff details:
  - `vllm/models/step5/nvidia/sparse_attention.py` modified +3/-4 (7 lines); hunks: -13,14 +13,13; -145,7 +144,7 @@ def _validate_step5_dsa_attention_contract(; symbols: _validate_step5_dsa_attention_contract, _plan_prefill
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/sparse_attention.py
@@ -13,14 +13,13 @@
-from vllm.utils.torch_utils import is_quantized_kv_cache
-from vllm.v1.kv_cache_interface import AttentionSpec
+from vllm.v1.kv_cache_interface import AttentionSpec, is_quantized_kv_cache
@@ -145,7 +144,7 @@ def _validate_step5_dsa_attention_contract(
-    alibi_slopes: torch.Tensor | None,
+    alibi_slopes: list[float] | torch.Tensor | None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/sparse_attention.py` modified +3/-4
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/sparse_attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62498 - [LoRA][Step5] Support LoRA for Step5

- Link: https://github.com/vllm-project/vllm/pull/62498
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/nvidia/vl.py`; associated commits `e2d334008769`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +154/-25, 292 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/model.py` modified +44/-23 (67 lines); hunks: -59,7 +59,11; -176,6 +180,12 @@ def step5_swa_attention_with_output(; symbols: step5_swa_attention_with_output, _validate_fused_qkv_indexer_weights, Step5SparseIndexerIndexTPLinear, __init__, touching `step5_swa_attention_with_output, _validate_fused_qkv_indexer_weights, Step5SparseIndexerIndexTPLinear`; `vllm/models/step5/nvidia/vl.py` modified +17/-1 (18 lines); hunks: -2,8 +2,24; symbols: Step5ForConditionalGeneration, get_mm_mapping, touching `Step5ForConditionalGeneration, get_mm_mapping`.
- Code diff details:
  - `vllm/models/step5/nvidia/model.py` modified +44/-23 (67 lines); hunks: -59,7 +59,11; -176,6 +180,12 @@ def step5_swa_attention_with_output(; symbols: step5_swa_attention_with_output, _validate_fused_qkv_indexer_weights, Step5SparseIndexerIndexTPLinear, __init__
  - `vllm/models/step5/nvidia/vl.py` modified +17/-1 (18 lines); hunks: -2,8 +2,24; symbols: Step5ForConditionalGeneration, get_mm_mapping
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/model.py
@@ -59,7 +59,11 @@
-from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsPP
+from vllm.model_executor.models.interfaces import (
+    MixtureOfExperts,
+    SupportsLoRA,
+    SupportsPP,
+)
diff -- vllm/models/step5/nvidia/vl.py
@@ -2,8 +2,24 @@
+from vllm.model_executor.models.interfaces import SupportsLoRA
+from vllm.model_executor.models.module_mapping import MultiModelKeys
+from .model import STEP5_PACKED_MODULES_MAPPING, STEP5_SHARE_EXPERT_MAPPER
-class Step5ForConditionalGeneration(Step3p7ForConditionalGeneration):
+class Step5ForConditionalGeneration(Step3p7ForConditionalGeneration, SupportsLoRA):
+    packed_modules_mapping = STEP5_PACKED_MODULES_MAPPING
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/model.py` modified +44/-23; `vllm/models/step5/nvidia/vl.py` modified +17/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/nvidia/vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62874 - [Rust Frontend] Pass attributed deltas and the tokenizer to tool parsers

- Link: https://github.com/vllm-project/vllm/pull/62874
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/step5.rs`; associated commits `6968d8313164`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 47 files, +272/-155, 1618 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/step5.rs` modified +10/-5 (15 lines); hunks: -1,6 +1,8; -22,7 +24,7 @@ pub struct Step5ToolParser {.
- Code diff details:
  - `rust/src/parser/src/tool/step5.rs` modified +10/-5 (15 lines); hunks: -1,6 +1,8; -22,7 +24,7 @@ pub struct Step5ToolParser {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/step5.rs
@@ -1,6 +1,8 @@
+use vllm_tokenizer::{DecodedText, DynTokenizer};
@@ -22,7 +24,7 @@ pub struct Step5ToolParser {
-    fn create(tools: &[Tool]) -> Result<Box<dyn ToolParser>> {
+    fn create(tools: &[Tool], _tokenizer: DynTokenizer) -> Result<Box<dyn ToolParser>> {
@@ -32,7 +34,7 @@ impl ToolParser for Step5ToolParser {
-    fn parse_into(&mut self, chunk: &str, output: &mut ToolParserOutput) -> Result<()> {
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/step5.rs` modified +10/-5
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #63147 - [Bugfix] Add SM100 support for Step-5-Preview

- Link: https://github.com/vllm-project/vllm/pull/63147
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/nvidia/sparse_attention.py`; associated commits `4a40c6113072`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +7/-3, 31 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/sparse_attention.py` modified +6/-2 (8 lines); hunks: -294,7 +294,7 @@ def __init__(; -894,7 +894,11 @@ def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:; symbols: __init__, customize_spec, supports_compute_capability, get_name, touching `__init__, customize_spec, supports_compute_capability`; `vllm/models/step5/nvidia/model.py` modified +1/-1 (2 lines); hunks: -1028,7 +1028,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/step5/nvidia/sparse_attention.py` modified +6/-2 (8 lines); hunks: -294,7 +294,7 @@ def __init__(; -894,7 +894,11 @@ def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:; symbols: __init__, customize_spec, supports_compute_capability, get_name
  - `vllm/models/step5/nvidia/model.py` modified +1/-1 (2 lines); hunks: -1028,7 +1028,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/sparse_attention.py
@@ -294,7 +294,7 @@ def __init__(
-            raise NotImplementedError("Step5 DSA requires SM90 or SM103")
+            raise NotImplementedError("Step5 DSA requires SM90, SM100 or SM103")
@@ -894,7 +894,11 @@ def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
-        return capability in (DeviceCapability(9, 0), DeviceCapability(10, 3))
+        return capability in (
+            DeviceCapability(9, 0),
diff -- vllm/models/step5/nvidia/model.py
@@ -1028,7 +1028,7 @@ def __init__(
-                    f"Step5 DSA requires SM90 or SM103; got {capability}."
+                    f"Step5 DSA requires SM90, SM100 or SM103; got {capability}."
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/sparse_attention.py` modified +6/-2; `vllm/models/step5/nvidia/model.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/sparse_attention.py`, `vllm/models/step5/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63496 - [LoRA] Reject incompatible MegaMoE backends during config validation

- Link: https://github.com/vllm-project/vllm/pull/63496
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/model.py`; associated commits `8e11a8a49e11`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +11/-7, 46 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/model.py` modified +0/-7 (7 lines); hunks: -2342,13 +2342,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/step5/nvidia/model.py` modified +0/-7 (7 lines); hunks: -2342,13 +2342,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/model.py
@@ -2342,13 +2342,6 @@ def __init__(
-        if (
-            vllm_config.lora_config is not None
-            and vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
-        ):
-            raise ValueError(
-                "Step5 LoRA is not supported with moe_backend='deep_gemm_mega_moe'"
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/model.py` modified +0/-7
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61837 - [ROCm][Model] Step-5-Preview support on ROCm

- Link: https://github.com/vllm-project/vllm/pull/61837
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/config/test_step5_mtp_config.py`, `tests/models/step5/test_amd_csa_metadata.py`, `tests/models/step5/test_amd_csa_paged.py`, `tests/models/step5/test_amd_csa_warmup.py`, `tests/models/step5/test_strided_summary_cache.py` and 35 files; associated commits `17550580e932`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +2495/-43, 2859 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/amd/model.py` added +780/-0 (780 lines); hunks: -0,0 +1,780; symbols: Step5SparseIndexer, __init__, linear, group_linear, touching `Step5SparseIndexer, __init__, linear`; `tests/models/step5/test_amd_csa_paged.py` added +258/-0 (258 lines); hunks: -0,0 +1,258; symbols: _paged, ref_select, ref_attention, test_select_regions_breaks_ties_by_region_id, touching `_paged, ref_select, ref_attention`; `vllm/models/step5/amd/mtp.py` added +240/-0 (240 lines); hunks: -0,0 +1,240; symbols: Step5MTPSharedHead, __init__, forward, Step5MultiTokenPredictorLayer, touching `Step5MTPSharedHead, __init__, forward`; `vllm/models/step5/amd/csa_attention.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: step5_csa_attention, step5_csa_attention_fake, touching `step5_csa_attention, step5_csa_attention_fake`.
- Code diff details:
  - `vllm/models/step5/amd/model.py` added +780/-0 (780 lines); hunks: -0,0 +1,780; symbols: Step5SparseIndexer, __init__, linear, group_linear
  - `tests/models/step5/test_amd_csa_paged.py` added +258/-0 (258 lines); hunks: -0,0 +1,258; symbols: _paged, ref_select, ref_attention, test_select_regions_breaks_ties_by_region_id
  - `vllm/models/step5/amd/mtp.py` added +240/-0 (240 lines); hunks: -0,0 +1,240; symbols: Step5MTPSharedHead, __init__, forward, Step5MultiTokenPredictorLayer
  - `vllm/models/step5/amd/csa_attention.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: step5_csa_attention, step5_csa_attention_fake
  - `vllm/models/step5/amd/ops/csa_paged.py` added +202/-0 (202 lines); hunks: -0,0 +1,202; symbols: _attention_paged_kernel, sparse_attention_paged
- Key code excerpts:

```diff
diff -- vllm/models/step5/amd/model.py
@@ -0,0 +1,780 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Step5 on ROCm: compressed sparse attention (CSA) and an FP32 residual."""
+from collections.abc import Iterable
+import torch
+from torch import nn
diff -- tests/models/step5/test_amd_csa_paged.py
@@ -0,0 +1,258 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Paged Step-5 CSA kernels vs PyTorch references on scrambled block tables.
+Each test mixes requests with their own block-table rows, and prefill, chunked
+prefill and decode rows, since a page- or request-addressing bug reads wrong
+tokens without changing any shape.
diff -- vllm/models/step5/amd/mtp.py
@@ -0,0 +1,240 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/amd/model.py` added +780/-0; `vllm/models/step5/amd/mtp.py` added +240/-0; `vllm/models/step5/amd/csa_attention.py` added +210/-0; `vllm/models/step5/amd/ops/csa_paged.py` added +202/-0; `vllm/models/step5/amd/csa_cache.py` added +154/-0; `vllm/models/step5/amd/checks.py` added +70/-0
  - tests: `tests/models/step5/test_amd_csa_paged.py` added +258/-0; `tests/models/step5/test_amd_csa_metadata.py` added +80/-0
- Risk and verification: The selected diff files include tests in `tests/models/step5/test_amd_csa_paged.py`, `tests/models/step5/test_amd_csa_metadata.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64833 - [ROCm][Step5] Require CDNA3 or newer for the sparse attention layers

- Link: https://github.com/vllm-project/vllm/pull/64833
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/amd/model.py`; associated commits `bf1dbed3ea0b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +7/-2, 30 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/amd/model.py` modified +5/-1 (6 lines); hunks: -48,7 +48,7; -438,6 +438,10 @@ def __init__(self, vllm_config: VllmConfig, prefix: str) ->...; symbols: __init__, _validate_sparse, touching `__init__, _validate_sparse`.
- Code diff details:
  - `vllm/models/step5/amd/model.py` modified +5/-1 (6 lines); hunks: -48,7 +48,7; -438,6 +438,10 @@ def __init__(self, vllm_config: VllmConfig, prefix: str) ->...; symbols: __init__, _validate_sparse
- Key code excerpts:

```diff
diff -- vllm/models/step5/amd/model.py
@@ -48,7 +48,7 @@
-from vllm.platforms.rocm import on_gfx1250
+from vllm.platforms.rocm import get_cdna_version, on_gfx1250
@@ -438,6 +438,10 @@ def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
+        if get_cdna_version() < 3:
+            raise NotImplementedError(
+                "Step-5 sparse attention on ROCm requires CDNA3 or newer."
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/amd/model.py` modified +5/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/amd/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65153 - [Bugfix][Step5] Size the KV block to the CSA tail ring

- Link: https://github.com/vllm-project/vllm/pull/65153
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/step5/test_csa_tail_ring_block_size.py`, `vllm/models/step5/common/csa_tail_ring.py`; associated commits `893d65b0a6f9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +145/-1, 170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/step5/test_csa_tail_ring_block_size.py` added +95/-0 (95 lines); hunks: -0,0 +1,95; symbols: _MultipleOf16, get_name, get_impl_cls, get_builder_cls, touching `_MultipleOf16, get_name, get_impl_cls`; `vllm/models/step5/common/csa_tail_ring.py` modified +50/-1 (51 lines); hunks: -17,12 +17,25; -127,6 +140,15 @@ def get_name() -> str:; symbols: _minimum_tail_ring_block_size, get_name, get_builder_cls, get_supported_kernel_block_sizes, touching `_minimum_tail_ring_block_size, get_name, get_builder_cls`.
- Code diff details:
  - `tests/models/step5/test_csa_tail_ring_block_size.py` added +95/-0 (95 lines); hunks: -0,0 +1,95; symbols: _MultipleOf16, get_name, get_impl_cls, get_builder_cls
  - `vllm/models/step5/common/csa_tail_ring.py` modified +50/-1 (51 lines); hunks: -17,12 +17,25; -127,6 +140,15 @@ def get_name() -> str:; symbols: _minimum_tail_ring_block_size, get_name, get_builder_cls, get_supported_kernel_block_sizes
- Key code excerpts:

```diff
diff -- tests/models/step5/test_csa_tail_ring_block_size.py
@@ -0,0 +1,95 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from types import SimpleNamespace
+import pytest
+import torch
+from vllm.config import set_current_vllm_config
diff -- vllm/models/step5/common/csa_tail_ring.py
@@ -17,12 +17,25 @@
+    MultipleOf,
-from vllm.v1.kv_cache_interface import CircularBufferSpec, KVCacheSpec
+from vllm.v1.kv_cache_interface import AttentionSpec, CircularBufferSpec, KVCacheSpec
+_TAIL_RING_BLOCK_SIZES = (32, 64, 128)
+def _minimum_tail_ring_block_size(
+    bytes_per_token: int, block_size: int, required_rows: int
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/step5/test_csa_tail_ring_block_size.py` added +95/-0
  - runtime: `vllm/models/step5/common/csa_tail_ring.py` modified +50/-1
- Risk and verification: The selected diff files include tests in `tests/models/step5/test_csa_tail_ring_block_size.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65504 - [Step5] Allow MegaMoE with pipeline parallelism

- Link: https://github.com/vllm-project/vllm/pull/65504
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/mega_moe.py`, `vllm/models/step5/nvidia/model.py`; associated commits `3b7181e9727c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +1/-6, 21 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/mega_moe.py` modified +0/-4 (4 lines); hunks: -124,10 +124,6 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/step5/nvidia/model.py` modified +1/-2 (3 lines); hunks: -758,8 +758,7 @@ def forward(; symbols: forward, _step5_use_sequence_parallel, touching `forward, _step5_use_sequence_parallel`.
- Code diff details:
  - `vllm/models/step5/nvidia/mega_moe.py` modified +0/-4 (4 lines); hunks: -124,10 +124,6 @@ def __init__(; symbols: __init__
  - `vllm/models/step5/nvidia/model.py` modified +1/-2 (3 lines); hunks: -758,8 +758,7 @@ def forward(; symbols: forward, _step5_use_sequence_parallel
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/mega_moe.py
@@ -124,10 +124,6 @@ def __init__(
-        if parallel.tensor_parallel_size > 1 and parallel.pipeline_parallel_size > 1:
-            raise ValueError(
-                "Step5 MegaMoE with TP requires sequence parallelism and PP=1"
-            )
diff -- vllm/models/step5/nvidia/model.py
@@ -758,8 +758,7 @@ def forward(
-        parallel.pipeline_parallel_size == 1
-        and parallel.enable_expert_parallel
+        parallel.enable_expert_parallel
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/mega_moe.py` modified +0/-4; `vllm/models/step5/nvidia/model.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/mega_moe.py`, `vllm/models/step5/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64836 - [ROCm][Step5] Exercise the real CSA decode and engine paths in tests

- Link: https://github.com/vllm-project/vllm/pull/64836
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/step5/test_amd_csa_paged.py`, `tests/models/step5/test_amd_model.py`; associated commits `dd4e40142a32`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +234/-48, 288 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/step5/test_amd_model.py` added +122/-0 (122 lines); hunks: -0,0 +1,122; symbols: tiny_step5, _prompt, test_sparse_prefill_matches_decode, spy, touching `tiny_step5, _prompt, test_sparse_prefill_matches_decode`; `tests/models/step5/test_amd_csa_paged.py` modified +112/-0 (112 lines); hunks: -256,3 +256,115 @@ def run(block: int):; symbols: run, test_decode_selects_and_attends_over_summaries, touching `run, test_decode_selects_and_attends_over_summaries`.
- Code diff details:
  - `tests/models/step5/test_amd_model.py` added +122/-0 (122 lines); hunks: -0,0 +1,122; symbols: tiny_step5, _prompt, test_sparse_prefill_matches_decode, spy
  - `tests/models/step5/test_amd_csa_paged.py` modified +112/-0 (112 lines); hunks: -256,3 +256,115 @@ def run(block: int):; symbols: run, test_decode_selects_and_attends_over_summaries
- Key code excerpts:

```diff
diff -- tests/models/step5/test_amd_model.py
@@ -0,0 +1,122 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Step5 CSA on ROCm through the engine, on the reduced registry checkpoint
+with top-k 16 so prompts past 128 tokens reach scored prefill and real decode
+selection.
+Dummy weights keep the logits nearly flat, so a decode wiring bug moves a
diff -- tests/models/step5/test_amd_csa_paged.py
@@ -256,3 +256,115 @@ def run(block: int):
+@pytest.mark.parametrize(
+    ("groups", "heads_per_group", "query_len", "kv_fp8"),
+    [(4, 16, 1, False), (1, 8, 4, True)],
+    ids=["tp1_decode_bf16_kv", "tp8_verify_fp8_kv"],
+)
+def test_decode_selects_and_attends_over_summaries(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/step5/test_amd_model.py` added +122/-0; `tests/models/step5/test_amd_csa_paged.py` modified +112/-0
- Risk and verification: The selected diff files include tests in `tests/models/step5/test_amd_model.py`, `tests/models/step5/test_amd_csa_paged.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63752 - [Bugfix][Model Loader] Reject stacked weights that received only some shards

- Link: https://github.com/vllm-project/vllm/pull/63752
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/model.py`; associated commits `101269e80fcc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +207/-72, 470 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/model.py` modified +6/-15 (21 lines); hunks: -11,7 +11,6; -477,6 +476,7 @@ class Step5FusedQKVIndexerLinear(QKVParallelLinear):; symbols: Step5FusedQKVIndexerLinear, __init__, local_index_q_size, local_index_k_size, touching `Step5FusedQKVIndexerLinear, __init__, local_index_q_size`.
- Code diff details:
  - `vllm/models/step5/nvidia/model.py` modified +6/-15 (21 lines); hunks: -11,7 +11,6; -477,6 +476,7 @@ class Step5FusedQKVIndexerLinear(QKVParallelLinear):; symbols: Step5FusedQKVIndexerLinear, __init__, local_index_q_size, local_index_k_size
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/model.py
@@ -11,7 +11,6 @@
-from typing_extensions import TypeIs
@@ -477,6 +476,7 @@ class Step5FusedQKVIndexerLinear(QKVParallelLinear):
+    shard_ids = ("q", "k", "v", *INDEXER_SHARD_IDS)
@@ -574,7 +574,6 @@ def __init__(
-        self._loaded_shards: set[str] = set()
@@ -588,11 +587,6 @@ def local_index_k_size(self) -> int:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/model.py` modified +6/-15
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65910 - [CI][Step5] Pin the starting block size in the CSA tail ring test

- Link: https://github.com/vllm-project/vllm/pull/65910
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/step5/test_csa_tail_ring_block_size.py`; associated commits `723b1c1aa1b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-2, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/step5/test_csa_tail_ring_block_size.py` modified +3/-2 (5 lines); hunks: -6,7 +6,7; -69,8 +69,9 @@ def get_kv_cache_spec(self, vllm_config):; symbols: get_kv_cache_spec, test_block_size_fits_tail_ring, touching `get_kv_cache_spec, test_block_size_fits_tail_ring`.
- Code diff details:
  - `tests/models/step5/test_csa_tail_ring_block_size.py` modified +3/-2 (5 lines); hunks: -6,7 +6,7; -69,8 +69,9 @@ def get_kv_cache_spec(self, vllm_config):; symbols: get_kv_cache_spec, test_block_size_fits_tail_ring
- Key code excerpts:

```diff
diff -- tests/models/step5/test_csa_tail_ring_block_size.py
@@ -6,7 +6,7 @@
-from vllm.config import set_current_vllm_config
+from vllm.config import CacheConfig, set_current_vllm_config
@@ -69,8 +69,9 @@ def get_kv_cache_spec(self, vllm_config):
-    num_kv_heads, dtype, speculative_tokens, page_size_padded, expected
+    num_kv_heads, dtype, speculative_tokens, page_size_padded, expected, monkeypatch
+    monkeypatch.setattr(CacheConfig, "DEFAULT_BLOCK_SIZE", _DEFAULT_BLOCK_SIZE)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/step5/test_csa_tail_ring_block_size.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tests/models/step5/test_csa_tail_ring_block_size.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65599 - [ROCm][Step5] Use one warp for CSA prefill sparse attention on CDNA3/CDNA4

- Link: https://github.com/vllm-project/vllm/pull/65599
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/amd/ops/csa_paged.py`; associated commits `c59d5459090e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-0, 26 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/amd/ops/csa_paged.py` modified +6/-0 (6 lines); hunks: -155,12 +155,15 @@ def sparse_attention_paged(; -197,6 +200,9 @@ def sparse_attention_paged(; symbols: sparse_attention_paged, touching `sparse_attention_paged`.
- Code diff details:
  - `vllm/models/step5/amd/ops/csa_paged.py` modified +6/-0 (6 lines); hunks: -155,12 +155,15 @@ def sparse_attention_paged(; -197,6 +200,9 @@ def sparse_attention_paged(; symbols: sparse_attention_paged
- Key code excerpts:

```diff
diff -- vllm/models/step5/amd/ops/csa_paged.py
@@ -155,12 +155,15 @@ def sparse_attention_paged(
+    from vllm.platforms.rocm import get_cdna_version
+    cdna = get_cdna_version()
@@ -197,6 +200,9 @@ def sparse_attention_paged(
+        # One wave per KV group keeps softmax reductions in-wave. Measured faster
+        # on CDNA4 for all KV dtypes and on CDNA3 for FP8 KV (BF16 is slower).
+        num_warps=1 if cdna == 4 or (fp8 and cdna == 3) else 4,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/amd/ops/csa_paged.py` modified +6/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/amd/ops/csa_paged.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65270 - [MRV2][Spec Decode] Fix mixed draft-model warmup token budget

- Link: https://github.com/vllm-project/vllm/pull/65270
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/warmup/step5_dsa_warmup.py`; associated commits `c9fce07da3b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +145/-20, 271 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/warmup/step5_dsa_warmup.py` modified +2/-1 (3 lines); hunks: -57,7 +57,8 @@ def run_step5_scored_prefill_warmup(worker: "Worker", topk: in...; symbols: run_step5_scored_prefill_warmup, touching `run_step5_scored_prefill_warmup`.
- Code diff details:
  - `vllm/model_executor/warmup/step5_dsa_warmup.py` modified +2/-1 (3 lines); hunks: -57,7 +57,8 @@ def run_step5_scored_prefill_warmup(worker: "Worker", topk: in...; symbols: run_step5_scored_prefill_warmup
- Key code excerpts:

```diff
diff -- vllm/model_executor/warmup/step5_dsa_warmup.py
@@ -57,7 +57,8 @@ def run_step5_scored_prefill_warmup(worker: "Worker", topk: int) -> bool:
-    # decode token of the mixed step.
+    # decode token of the mixed step. The 16-token margin also covers one
+    # correction slot for each of the mixed step's two requests.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/warmup/step5_dsa_warmup.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/warmup/step5_dsa_warmup.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49459 - [Model Loader] Remove per-load completeness checks

- Link: https://github.com/vllm-project/vllm/pull/49459
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/amd/mtp.py`, `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/nvidia/mtp.py`; associated commits `a34565bc7736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +212/-1003, 2184 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/hy_v4/nvidia/mtp.py` modified +0/-28 (28 lines); hunks: -892,32 +892,4 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, touching `load_weights`; `vllm/models/minimax_m3/amd/mtp.py` modified +2/-24 (26 lines); hunks: -20,7 +20,6; -38,9 +37,7; symbols: compute_logits, _get_mtp_layer_idx_from_weight_name, _map_checkpoint_name, load_weights, touching `compute_logits, _get_mtp_layer_idx_from_weight_name, _map_checkpoint_name`; `vllm/models/minimax_m3/nvidia/mtp.py` modified +2/-24 (26 lines); hunks: -3,7 +3,6; -20,9 +19,7; symbols: compute_logits, _get_mtp_layer_idx_from_weight_name, _map_checkpoint_name, load_weights, touching `compute_logits, _get_mtp_layer_idx_from_weight_name, _map_checkpoint_name`; `vllm/model_executor/models/bailing_moe_mtp.py` modified +1/-24 (25 lines); hunks: -20,9 +20,6; -261,7 +258,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, load_param, load_lm_head, touching `load_weights, load_param, load_lm_head`.
- Code diff details:
  - `vllm/models/hy_v4/nvidia/mtp.py` modified +0/-28 (28 lines); hunks: -892,32 +892,4 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
  - `vllm/models/minimax_m3/amd/mtp.py` modified +2/-24 (26 lines); hunks: -20,7 +20,6; -38,9 +37,7; symbols: compute_logits, _get_mtp_layer_idx_from_weight_name, _map_checkpoint_name, load_weights
  - `vllm/models/minimax_m3/nvidia/mtp.py` modified +2/-24 (26 lines); hunks: -3,7 +3,6; -20,9 +19,7; symbols: compute_logits, _get_mtp_layer_idx_from_weight_name, _map_checkpoint_name, load_weights
  - `vllm/model_executor/models/bailing_moe_mtp.py` modified +1/-24 (25 lines); hunks: -20,9 +20,6; -261,7 +258,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, load_param, load_lm_head
  - `vllm/model_executor/models/deepseek_mtp.py` modified +0/-22 (22 lines); hunks: -21,9 +21,6; -519,25 +516,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, _rewrite_spec_layer_name
- Key code excerpts:

```diff
diff -- vllm/models/hy_v4/nvidia/mtp.py
@@ -892,32 +892,4 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-        unassigned_all = sorted(set(params_dict) - loaded_params)
-        # KVCacheScaleParameter (``k_scale`` / ``v_scale`` / ``q_scale`` /
-        # ``prob_scale``) is created by ``BaseKVCacheMethod.create_weights`` for
-        # every Attention layer that runs on an fp8-family quant method, and
-        # its -1.0 sentinel is replaced by the runtime default (1.0) in
-        # ``process_weights_after_loading`` -- which runs *after* this method.
diff -- vllm/models/minimax_m3/amd/mtp.py
@@ -20,7 +20,6 @@
-import regex as re
@@ -38,9 +37,7 @@
-from vllm.model_executor.model_loader.mtp_validation import (
-    is_mtp_completeness_check_enabled,
-)
+from vllm.model_executor.model_loader.reload import weight_update_active
diff -- vllm/models/minimax_m3/nvidia/mtp.py
@@ -3,7 +3,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/hy_v4/nvidia/mtp.py` modified +0/-28; `vllm/models/minimax_m3/amd/mtp.py` modified +2/-24; `vllm/models/minimax_m3/nvidia/mtp.py` modified +2/-24; `vllm/model_executor/models/bailing_moe_mtp.py` modified +1/-24; `vllm/model_executor/models/deepseek_mtp.py` modified +0/-22; `vllm/model_executor/models/step3p5_mtp.py` modified +0/-22
- Risk and verification: Runtime changes concentrate in `vllm/models/hy_v4/nvidia/mtp.py`, `vllm/models/minimax_m3/amd/mtp.py`, `vllm/models/minimax_m3/nvidia/mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66000 - [Bugfix][Step5][Spec Decode] Skip VllmConfig re-validation for the MTP draft config

- Link: https://github.com/vllm-project/vllm/pull/66000
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/step5/test_mtp_config.py`, `vllm/models/step5/nvidia/mtp.py`; associated commits `0e7ce45962af`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +61/-8, 98 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/step5/test_mtp_config.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: test_mtp_config_view, touching `test_mtp_config_view`; `vllm/models/step5/nvidia/mtp.py` modified +5/-2 (7 lines); hunks: -1,7 +1,7; -51,7 +51,10 @@ def _get_mtp_vllm_config(vllm_config: VllmConfig) -> VllmConfig:; symbols: _get_mtp_vllm_config, _get_mtp_config, touching `_get_mtp_vllm_config, _get_mtp_config`.
- Code diff details:
  - `tests/models/step5/test_mtp_config.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: test_mtp_config_view
  - `vllm/models/step5/nvidia/mtp.py` modified +5/-2 (7 lines); hunks: -1,7 +1,7; -51,7 +51,10 @@ def _get_mtp_vllm_config(vllm_config: VllmConfig) -> VllmConfig:; symbols: _get_mtp_vllm_config, _get_mtp_config
- Key code excerpts:

```diff
diff -- tests/models/step5/test_mtp_config.py
@@ -0,0 +1,47 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Step5 MTP drafter config view on the NVIDIA path."""
+import pytest
+from vllm.engine.arg_utils import EngineArgs
+from vllm.platforms import current_platform
diff -- vllm/models/step5/nvidia/mtp.py
@@ -1,7 +1,7 @@
-from copy import deepcopy
+from copy import copy, deepcopy
@@ -51,7 +51,10 @@ def _get_mtp_vllm_config(vllm_config: VllmConfig) -> VllmConfig:
-    return replace(vllm_config, model_config=speculative_config.draft_model_config)
+    # A view of already-initialized configs: do not re-run deployment-level init.
+    model_config = copy(speculative_config.draft_model_config)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/step5/test_mtp_config.py` added +47/-0
  - runtime: `vllm/models/step5/nvidia/mtp.py` modified +5/-2
- Risk and verification: The selected diff files include tests in `tests/models/step5/test_mtp_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63373 - [Core] Remove Model Runner V1

- Link: https://github.com/vllm-project/vllm/pull/63373
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/warmup/step5_dsa_warmup.py`; associated commits `aac1b2a4f36e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 435 files, +1693/-40769, 44400 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/warmup/step5_dsa_warmup.py` modified +2/-3 (5 lines); hunks: -8,14 +8,13; -71,7 +70,7 @@ def run_step5_scored_prefill_warmup(worker: "Worker", topk: in...; symbols: run_step5_scored_prefill_warmup, touching `run_step5_scored_prefill_warmup`.
- Code diff details:
  - `vllm/model_executor/warmup/step5_dsa_warmup.py` modified +2/-3 (5 lines); hunks: -8,14 +8,13; -71,7 +70,7 @@ def run_step5_scored_prefill_warmup(worker: "Worker", topk: in...; symbols: run_step5_scored_prefill_warmup
- Key code excerpts:

```diff
diff -- vllm/model_executor/warmup/step5_dsa_warmup.py
@@ -8,14 +8,13 @@
-from typing import TYPE_CHECKING, cast
+from typing import TYPE_CHECKING
-    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
@@ -71,7 +70,7 @@ def run_step5_scored_prefill_warmup(worker: "Worker", topk: int) -> bool:
-            cast("GPUModelRunner", runner),
+            runner,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/warmup/step5_dsa_warmup.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/warmup/step5_dsa_warmup.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- Link: https://github.com/vllm-project/vllm/pull/65158
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/step5/test_amd_csa_paged.py`, `vllm/model_executor/warmup/step5_dsa_warmup.py`, `vllm/models/step5/amd/model.py`, `vllm/models/step5/amd/ops/csa_paged.py`, `vllm/models/step5/common/csa_tail_ring.py` and 14 files; associated commits `9b9bd049a736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1847 files, +15690/-15306, 84674 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/minimax_m3/amd/model.py` modified +41/-41 (82 lines); hunks: -2,9 +2,9; -194,16 +194,16 @@ def _sparse_attention_layer_ordinals(config: PreTrainedCon...; symbols: _sparse_attention_layer_ordinals, _should_skip_index_topk, _is_moe_layer, _build_rotary_emb, touching `_sparse_attention_layer_ordinals, _should_skip_index_topk, _is_moe_layer`; `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/model.py` modified +31/-31 (62 lines); hunks: -1,27 +1,27; -39,13 +39,13; symbols: register, extension, resolved, touching `register, extension, resolved`; `vllm/models/minimax_m3/nvidia/model.py` modified +20/-20 (40 lines); hunks: -201,7 +201,7 @@ def _is_moe_layer(config: PreTrainedConfig, layer_id: int) -...; -278,7 +278,7 @@ def _row_parallel_reduce_scatter(; symbols: _is_moe_layer, _use_mega_moe, _row_parallel_reduce_scatter, _mega_moe_expert_params_mapping, touching `_is_moe_layer, _use_mega_moe, _row_parallel_reduce_scatter`; `vllm/models/deepseek_v41/amd/vl_model.py` modified +17/-17 (34 lines); hunks: -2,18 +2,18; -94,7 +94,7 @@ class DeepseekV4VLImagePixelInputs(TensorSchema):; symbols: DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, touching `DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM`.
- Code diff details:
  - `vllm/models/minimax_m3/amd/model.py` modified +41/-41 (82 lines); hunks: -2,9 +2,9; -194,16 +194,16 @@ def _sparse_attention_layer_ordinals(config: PreTrainedCon...; symbols: _sparse_attention_layer_ordinals, _should_skip_index_topk, _is_moe_layer, _build_rotary_emb
  - `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/model.py` modified +31/-31 (62 lines); hunks: -1,27 +1,27; -39,13 +39,13; symbols: register, extension, resolved
  - `vllm/models/minimax_m3/nvidia/model.py` modified +20/-20 (40 lines); hunks: -201,7 +201,7 @@ def _is_moe_layer(config: PreTrainedConfig, layer_id: int) -...; -278,7 +278,7 @@ def _row_parallel_reduce_scatter(; symbols: _is_moe_layer, _use_mega_moe, _row_parallel_reduce_scatter, _mega_moe_expert_params_mapping
  - `vllm/models/deepseek_v41/amd/vl_model.py` modified +17/-17 (34 lines); hunks: -2,18 +2,18; -94,7 +94,7 @@ class DeepseekV4VLImagePixelInputs(TensorSchema):; symbols: DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM
  - `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +17/-17 (34 lines); hunks: -2,18 +2,18; -87,7 +87,7 @@ class DeepseekV4VLImagePixelInputs(TensorSchema):; symbols: DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM
- Key code excerpts:

```diff
diff -- vllm/models/minimax_m3/amd/model.py
@@ -2,9 +2,9 @@
-Self-contained per-platform impl (mirrors ``deepseek_v4/amd``). It is identical
-to ``../nvidia/model.py`` except for RMS normalization: FlashInfer's Gemma
-RMSNorm kernels are CUDA-only, so ``MiniMAXGemmaRMSNorm`` here uses a native
+Self-contained per-platform impl (mirrors `deepseek_v4/amd`). It is identical
+to `../nvidia/model.py` except for RMS normalization: FlashInfer's Gemma
+RMSNorm kernels are CUDA-only, so `MiniMAXGemmaRMSNorm` here uses a native
diff -- vllm/models/kimi_k3/nvidia/specialized_decode/drafter/model.py
@@ -1,27 +1,27 @@
-"""The specialized decode's DSpark drafter (``decode_backend=latency_specialized``).
+"""The specialized decode's DSpark drafter (`decode_backend=latency_specialized`).
-What changes against the stock ``K3DSparkForCausalLM`` (all exact):
-- ``context_proj`` (5 x 7168 -> 7168, 514 MB BF16) is replicated on every TP rank
+What changes against the stock `K3DSparkForCausalLM` (all exact):
+- `context_proj` (5 x 7168 -> 7168, 514 MB BF16) is replicated on every TP rank
diff -- vllm/models/minimax_m3/nvidia/model.py
@@ -201,7 +201,7 @@ def _is_moe_layer(config: PreTrainedConfig, layer_id: int) -> bool:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/minimax_m3/amd/model.py` modified +41/-41; `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/model.py` modified +31/-31; `vllm/models/minimax_m3/nvidia/model.py` modified +20/-20; `vllm/models/deepseek_v41/amd/vl_model.py` modified +17/-17; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +17/-17; `vllm/models/minimax_m3/common/sparse_attention.py` modified +17/-17
- Risk and verification: Runtime changes concentrate in `vllm/models/minimax_m3/amd/model.py`, `vllm/models/kimi_k3/nvidia/specialized_decode/drafter/model.py`, `vllm/models/minimax_m3/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/stepfun-ai/Step-5-Preview.yaml`, `rust/src/chat/tests/grammar_replay/Step-5-Preview.json`, `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt`, `rust/src/chat/tests/templates/step5_vl.jinja`, `rust/src/parser/src/tool/step5.rs` and 57 files; associated commits `1bd28e713bb9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +78/-100, 268 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \; `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm; `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:; `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \.
- Code diff details:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- Key code excerpts:

```diff
diff -- docker/Dockerfile.efa
@@ -1,100 +1,33 @@
-# AWS EFA variant of a vllm-openai image. Adds the EFA userspace stack
-# (libfabric, aws-ofi-nccl, hwloc), the EFA Mooncake wheel (x86_64 only),
-# and DeepEP rebuilt from the amazon-contributing fork for NCCL GIN over EFA.
+# DeepEP for AWS EFA on top of a vllm-openai image: rebuilds DeepEP from the
+# amazon-contributing fork, whose deepep_v2 backend carries EP traffic over EFA
+# through NCCL GIN, and routes NCCL over aws-ofi-nccl. Published as *-efa.
diff -- docker/Dockerfile
@@ -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=
+# AWS EFA userspace (libfabric, aws-ofi-nccl), installed with the KV connectors.
+ARG EFA_INSTALLER_VERSION=1.51.0
+ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c
@@ -1210,6 +1213,8 @@ RUN mv vllm src/vllm
+ARG EFA_INSTALLER_VERSION
+ARG EFA_INSTALLER_SHA256
diff -- docs/contributing/dockerfile/dockerfile.md
@@ -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional source-built Triton
```

- Extracted files (not manually reviewed):
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- Risk and verification: The selected diff files include tests in `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65755 - [Bugfix][Step5] Fix FP32 residual truncation at pipeline boundaries

- Link: https://github.com/vllm-project/vllm/pull/65755
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/model.py`; associated commits `078f855f9c05`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +122/-4, 191 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/model.py` modified +12/-3 (15 lines); hunks: -70,7 +70,6; -2090,8 +2089,18 @@ def __init__(self, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, make_empty_intermediate_tensors, embed_input_ids, touching `__init__, make_empty_intermediate_tensors, embed_input_ids`.
- Code diff details:
  - `vllm/models/step5/nvidia/model.py` modified +12/-3 (15 lines); hunks: -70,7 +70,6; -2090,8 +2089,18 @@ def __init__(self, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, make_empty_intermediate_tensors, embed_input_ids
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/model.py
@@ -70,7 +70,6 @@
-    make_empty_intermediate_tensors_factory,
@@ -2090,8 +2089,18 @@ def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
-        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
-            ["hidden_states"], config.hidden_size
+    def make_empty_intermediate_tensors(
+        self, batch_size: int, dtype: torch.dtype, device: torch.device
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/model.py` modified +12/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67071 - [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases

- Link: https://github.com/vllm-project/vllm/pull/67071
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/stepfun-ai/Step-5-Preview.yaml`; associated commits `3b95523ed904`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 153 files, +199/-462, 2952 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/stepfun-ai/Step-5-Preview.yaml` modified +0/-2 (2 lines); hunks: -38,8 +38,6 @@ model:; `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM, touching `LLM`; `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization, touching `CacheConfig, device_memory_utilization`; `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len, touching `_auto_fit_max_model_len`.
- Code diff details:
  - `recipes/models/stepfun-ai/Step-5-Preview.yaml` modified +0/-2 (2 lines); hunks: -38,8 +38,6 @@ model:
  - `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM
  - `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization
  - `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len
  - `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2 (3 lines); hunks: -202,8 +202,7 @@ def _dummy_pooler_run_task(; symbols: _dummy_pooler_run_task, dummy_pooler_run
- Key code excerpts:

```diff
diff -- recipes/models/stepfun-ai/Step-5-Preview.yaml
@@ -38,8 +38,6 @@ model:
-    - "--gpu-memory-utilization"
-    - "0.85"
diff -- vllm/entrypoints/llm.py
@@ -110,6 +110,10 @@ class LLM(
+            With the extensible KV cache (the default on CUDA and ROCm), leave
+            it unset unless the GPU is shared with other processes or
+            something else needs memory that vLLM does not measure; see the
+            "GPU Memory Utilization" section of the optimization guide.
diff -- vllm/config/cache.py
@@ -224,7 +224,14 @@ class CacheConfig:
-    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`."""
+    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`.
+    With the extensible KV cache (the default on CUDA and ROCm), leave this
+    unset unless something needs memory that vLLM does not measure: other
+    processes sharing the GPU (including ones that allocate after vLLM has
+    started), unified-memory devices whose memory the CPU also uses, weight
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/stepfun-ai/Step-5-Preview.yaml` modified +0/-2
  - runtime: `vllm/entrypoints/llm.py` modified +4/-0; `vllm/config/cache.py` modified +8/-1; `vllm/v1/core/kv_cache_planning.py` modified +7/-2; `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/entrypoints/llm.py`, `vllm/config/cache.py`, `vllm/v1/core/kv_cache_planning.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61452 - [Core][KV Cache] Move KV cache allocation policy out of KVCacheSpecs (RFC #42449 part 2)

- Link: https://github.com/vllm-project/vllm/pull/61452
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/step5/test_csa_tail_ring_block_size.py`, `vllm/models/step5/common/csa_tail_ring.py`, `vllm/models/step5/common/sparse_summary_cache.py`; associated commits `43c1db8c9f30`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 290 files, +6665/-8195, 32121 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/step5/test_csa_tail_ring_block_size.py` modified +12/-9 (21 lines); hunks: -11,7 +11,8; -47,13 +48,15 @@ def __init__(; symbols: __init__, get_attn_backend, get_kv_cache_spec, get_kv_cache_config, touching `__init__, get_attn_backend, get_kv_cache_spec`; `vllm/models/step5/common/csa_tail_ring.py` modified +8/-6 (14 lines); hunks: -19,7 +19,8; -91,7 +92,7 @@ class Step5CSATailRingMetadataBuilder(AttentionMetadataBuilder):; symbols: Step5CSATailRingMetadataBuilder, __init__, get_kv_cache_spec, get_kv_cache_config, touching `Step5CSATailRingMetadataBuilder, __init__, get_kv_cache_spec`; `vllm/models/step5/common/sparse_summary_cache.py` modified +5/-3 (8 lines); hunks: -15,7 +15,8; -140,18 +141,19 @@ def __init__(; symbols: __init__, get_attn_backend, get_kv_cache_spec, get_kv_cache_config, touching `__init__, get_attn_backend, get_kv_cache_spec`.
- Code diff details:
  - `tests/models/step5/test_csa_tail_ring_block_size.py` modified +12/-9 (21 lines); hunks: -11,7 +11,8; -47,13 +48,15 @@ def __init__(; symbols: __init__, get_attn_backend, get_kv_cache_spec, get_kv_cache_config
  - `vllm/models/step5/common/csa_tail_ring.py` modified +8/-6 (14 lines); hunks: -19,7 +19,8; -91,7 +92,7 @@ class Step5CSATailRingMetadataBuilder(AttentionMetadataBuilder):; symbols: Step5CSATailRingMetadataBuilder, __init__, get_kv_cache_spec, get_kv_cache_config
  - `vllm/models/step5/common/sparse_summary_cache.py` modified +5/-3 (8 lines); hunks: -15,7 +15,8; -140,18 +141,19 @@ def __init__(; symbols: __init__, get_attn_backend, get_kv_cache_spec, get_kv_cache_config
- Key code excerpts:

```diff
diff -- tests/models/step5/test_csa_tail_ring_block_size.py
@@ -11,7 +11,8 @@
-from vllm.v1.kv_cache_interface import FullAttentionSpec
+from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
+from vllm.v1.kv_cache_interface import AttentionSpec
@@ -47,13 +48,15 @@ def __init__(
-    def get_kv_cache_spec(self, vllm_config):
-        return FullAttentionSpec(
diff -- vllm/models/step5/common/csa_tail_ring.py
@@ -19,7 +19,8 @@
-from vllm.v1.kv_cache_interface import AttentionSpec, CircularBufferSpec, KVCacheSpec
+from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
+from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, KVCacheSpec
@@ -91,7 +92,7 @@ class Step5CSATailRingMetadataBuilder(AttentionMetadataBuilder):
-        spec = cast(CircularBufferSpec, self.kv_cache_spec)
+        spec = cast(AttentionSpec, self.kv_cache_spec)
diff -- vllm/models/step5/common/sparse_summary_cache.py
@@ -15,7 +15,8 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/step5/test_csa_tail_ring_block_size.py` modified +12/-9
  - runtime: `vllm/models/step5/common/csa_tail_ring.py` modified +8/-6; `vllm/models/step5/common/sparse_summary_cache.py` modified +5/-3
- Risk and verification: The selected diff files include tests in `tests/models/step5/test_csa_tail_ring_block_size.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67533 - [Chore] Remove deprecated `rope_scaling` usage and forbid it in pre-commit

- Link: https://github.com/vllm-project/vllm/pull/67533
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/amd/model.py`, `vllm/models/step5/nvidia/model.py`, `vllm/transformers_utils/configs/step5.py`; associated commits `fc870cd1522b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +116/-218, 811 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/model.py` modified +5/-7 (12 lines); hunks: -857,7 +857,7 @@ def __init__(; -880,7 +880,7 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/step5/amd/model.py` modified +3/-3 (6 lines); hunks: -203,7 +203,7 @@ def _num_attention_heads(config: Step5Config, layer_type: st...; -336,12 +336,12 @@ def _is_sparse_layer(config: Step5Config, layer_idx: int)...; symbols: _num_attention_heads, _rope_parameters, _is_sparse_layer, _rope_scaling, touching `_num_attention_heads, _rope_parameters, _is_sparse_layer`; `vllm/transformers_utils/configs/step5.py` modified +2/-2 (4 lines); hunks: -71,7 +71,7 @@ def __init__(; -134,7 +134,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/step5/nvidia/model.py` modified +5/-7 (12 lines); hunks: -857,7 +857,7 @@ def __init__(; -880,7 +880,7 @@ def __init__(; symbols: __init__
  - `vllm/models/step5/amd/model.py` modified +3/-3 (6 lines); hunks: -203,7 +203,7 @@ def _num_attention_heads(config: Step5Config, layer_type: st...; -336,12 +336,12 @@ def _is_sparse_layer(config: Step5Config, layer_idx: int)...; symbols: _num_attention_heads, _rope_parameters, _is_sparse_layer, _rope_scaling
  - `vllm/transformers_utils/configs/step5.py` modified +2/-2 (4 lines); hunks: -71,7 +71,7 @@ def __init__(; -134,7 +134,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/model.py
@@ -857,7 +857,7 @@ def __init__(
-        rope_scaling: dict[str, Any] | None = None,
+        rope_parameters: dict[str, Any] | None = None,
@@ -880,7 +880,7 @@ def __init__(
-            dict(rope_scaling) if rope_scaling is not None else {}
+            dict(rope_parameters) if rope_parameters is not None else {}
@@ -893,7 +893,7 @@ def __init__(
diff -- vllm/models/step5/amd/model.py
@@ -203,7 +203,7 @@ def _num_attention_heads(config: Step5Config, layer_type: str) -> int:
-    rope_parameters = dict(_rope_scaling(config, layer_idx) or {})
+    rope_parameters = dict(_layer_rope_parameters(config, layer_idx) or {})
@@ -336,12 +336,12 @@ def _is_sparse_layer(config: Step5Config, layer_idx: int) -> bool:
-def _rope_scaling(config: Step5Config, layer_idx: int) -> dict | None:
+def _layer_rope_parameters(config: Step5Config, layer_idx: int) -> dict | None:
-    return getattr(config, "rope_scaling", None)
diff -- vllm/transformers_utils/configs/step5.py
@@ -71,7 +71,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/model.py` modified +5/-7; `vllm/models/step5/amd/model.py` modified +3/-3; `vllm/transformers_utils/configs/step5.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/amd/model.py`, `vllm/transformers_utils/configs/step5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67297 - [Perf] Use `slots=True` on all internal dataclasses

- Link: https://github.com/vllm-project/vllm/pull/67297
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/common/config.py`; associated commits `ce72586f8ade`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 526 files, +995/-966, 8539 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/layers/fused_moe/config.py` modified +1/-1 (2 lines); hunks: -1063,7 +1063,7 @@ def biased_moe_quant_config(; symbols: biased_moe_quant_config, FusedMoEParallelConfig, touching `biased_moe_quant_config, FusedMoEParallelConfig`; `vllm/model_executor/layers/quantization/turboquant/config.py` modified +1/-1 (2 lines); hunks: -41,7 +41,7; symbols: TurboQuantConfig, touching `TurboQuantConfig`; `vllm/models/minimax_m3/amd/mono/config.py` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ def qkv_rows(idx_heads: int) -> int:; symbols: qkv_rows, IndexHeads, touching `qkv_rows, IndexHeads`; `vllm/models/step5/common/config.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: Step5SparseConfig, touching `Step5SparseConfig`.
- Code diff details:
  - `vllm/model_executor/layers/fused_moe/config.py` modified +1/-1 (2 lines); hunks: -1063,7 +1063,7 @@ def biased_moe_quant_config(; symbols: biased_moe_quant_config, FusedMoEParallelConfig
  - `vllm/model_executor/layers/quantization/turboquant/config.py` modified +1/-1 (2 lines); hunks: -41,7 +41,7; symbols: TurboQuantConfig
  - `vllm/models/minimax_m3/amd/mono/config.py` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ def qkv_rows(idx_heads: int) -> int:; symbols: qkv_rows, IndexHeads
  - `vllm/models/step5/common/config.py` modified +1/-1 (2 lines); hunks: -8,7 +8,7; symbols: Step5SparseConfig
  - `vllm/v1/kv_offload/config.py` modified +5/-5 (10 lines); hunks: -7,7 +7,7; -21,7 +21,7 @@ class OffloadingGroupConfig:; symbols: OffloadingGroupConfig, OffloadingModelConfig, OffloadingCacheConfig
- Key code excerpts:

```diff
diff -- vllm/model_executor/layers/fused_moe/config.py
@@ -1063,7 +1063,7 @@ def biased_moe_quant_config(
-@dataclass
+@dataclass(slots=True)
diff -- vllm/model_executor/layers/quantization/turboquant/config.py
@@ -41,7 +41,7 @@
-@dataclass
+@dataclass(slots=True)
diff -- vllm/models/minimax_m3/amd/mono/config.py
@@ -58,7 +58,7 @@ def qkv_rows(idx_heads: int) -> int:
-@dataclass(frozen=True)
+@dataclass(frozen=True, slots=True)
diff -- vllm/models/step5/common/config.py
@@ -8,7 +8,7 @@
-@dataclass(frozen=True)
+@dataclass(frozen=True, slots=True)
diff -- vllm/v1/kv_offload/config.py
@@ -7,7 +7,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/layers/fused_moe/config.py` modified +1/-1; `vllm/model_executor/layers/quantization/turboquant/config.py` modified +1/-1; `vllm/models/minimax_m3/amd/mono/config.py` modified +1/-1; `vllm/models/step5/common/config.py` modified +1/-1; `vllm/v1/kv_offload/config.py` modified +5/-5; `vllm/distributed/ec_transfer/ec_connector/mooncake/config.py` modified +1/-1
  - tests: `tests/test_config.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tests/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62550 - [Model] Add opt-in PrimTS attention for Step5 on Blackwell

- Link: https://github.com/vllm-project/vllm/pull/62550
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/step5/test_prims_ts_attention.py`, `vllm/models/step5/common/ops/prefill_indexer_metadata.py`, `vllm/models/step5/common/ops/sparse_indexer.py`, `vllm/models/step5/nvidia/flashinfer_sparse.py`, `vllm/models/step5/nvidia/model.py` and 9 files; associated commits `a4c6f3b747f0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +1504/-118, 2315 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/prims_ts.py` added +568/-0 (568 lines); hunks: -0,0 +1,568; symbols: uses_prims_ts_attention, get_kv_cache_and_scales, _require_qkv, _sparse_wrapper, touching `uses_prims_ts_attention, get_kv_cache_and_scales, _require_qkv`; `vllm/models/step5/nvidia/sparse_attention.py` modified +258/-33 (291 lines); hunks: -9,7 +9,7; -33,6 +33,11; symbols: _PrefillLayout, _upload, _shared_adapter, touching `_PrefillLayout, _upload, _shared_adapter`; `tests/models/step5/test_prims_ts_attention.py` added +290/-0 (290 lines); hunks: -0,0 +1,290; symbols: full_precision_matmul, _metadata, test_prims_ts_routes_by_cache_dtype_and_padded_batch_size, _require_cuda, touching `full_precision_matmul, _metadata, test_prims_ts_routes_by_cache_dtype_and_padded_batch_size`; `vllm/models/step5/common/ops/sparse_indexer.py` modified +95/-22 (117 lines); hunks: -414,27 +414,77 @@ def pack_decode_summary_pages(; -464,9 +514,15 @@ def _stable_topk_regions(; symbols: pack_decode_summary_pages, _emit_all_regions, _all_region_ids, _all_regions, touching `pack_decode_summary_pages, _emit_all_regions, _all_region_ids`.
- Code diff details:
  - `vllm/models/step5/nvidia/prims_ts.py` added +568/-0 (568 lines); hunks: -0,0 +1,568; symbols: uses_prims_ts_attention, get_kv_cache_and_scales, _require_qkv, _sparse_wrapper
  - `vllm/models/step5/nvidia/sparse_attention.py` modified +258/-33 (291 lines); hunks: -9,7 +9,7; -33,6 +33,11; symbols: _PrefillLayout, _upload, _shared_adapter
  - `tests/models/step5/test_prims_ts_attention.py` added +290/-0 (290 lines); hunks: -0,0 +1,290; symbols: full_precision_matmul, _metadata, test_prims_ts_routes_by_cache_dtype_and_padded_batch_size, _require_cuda
  - `vllm/models/step5/common/ops/sparse_indexer.py` modified +95/-22 (117 lines); hunks: -414,27 +414,77 @@ def pack_decode_summary_pages(; -464,9 +514,15 @@ def _stable_topk_regions(; symbols: pack_decode_summary_pages, _emit_all_regions, _all_region_ids, _all_regions
  - `vllm/models/step5/nvidia/model.py` modified +44/-12 (56 lines); hunks: -171,7 +171,7 @@ def step5_swa_attention_with_output(; -1018,7 +1018,8 @@ def __init__(; symbols: step5_swa_attention_with_output, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/prims_ts.py
@@ -0,0 +1,568 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""BF16/FP8 PrimTS attention plans for Step5's cache and selector ABI."""
+import math
+import torch
+from .flashinfer_sparse import Step5FlashInferSparse
diff -- vllm/models/step5/nvidia/sparse_attention.py
@@ -9,7 +9,7 @@
-from vllm.config import get_current_vllm_config_or_none
+from vllm.config import VllmConfig, get_current_vllm_config_or_none
@@ -33,6 +33,11 @@
+_PRIMS_TS_CAPABILITIES = (
+    DeviceCapability(10, 0),
+    DeviceCapability(10, 3),
diff -- tests/models/step5/test_prims_ts_attention.py
@@ -0,0 +1,290 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/prims_ts.py` added +568/-0; `vllm/models/step5/nvidia/sparse_attention.py` modified +258/-33; `vllm/models/step5/common/ops/sparse_indexer.py` modified +95/-22; `vllm/models/step5/nvidia/model.py` modified +44/-12; `vllm/models/step5/common/ops/prefill_indexer_metadata.py` modified +47/-8; `vllm/models/step5/nvidia/ops/qkv_indexer_norm_rope.py` modified +40/-8
  - tests: `tests/models/step5/test_prims_ts_attention.py` added +290/-0
- Risk and verification: The selected diff files include tests in `tests/models/step5/test_prims_ts_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68129 - [Perf][Step5] Keep PrimTS SWA verify batches on the decode plan

- Status/date: merged / 2026-11-19T04:08:47Z
- Manual diff review of all 3 changed files, +82/−2, 136 diff lines. [Upstream PR](https://github.com/vllm-project/vllm/pull/68129)

A uniform speculative verification batch with four drafts has query length five. The previous hard limit of four selected the prefill plan for that shape even though the PrimTS paged decode plan can handle it.

sparse_attention.py passes the configured number of speculative tokens into Step5PrimsTSSWA. The SWA wrapper accepts uniform batches up to max(4, num_speculative_tokens + 1) for the decode plan. Its existing token-count check still distinguishes nonuniform batches. [Source at the reviewed revision](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/models/step5/nvidia/prims_ts.py#L362)

```python
decode = n == requests * qlen and qlen <= self.max_decode_query_len
```

The third changed file, tests/models/step5/test_prims_ts_attention.py, uses seven live rows plus one padded row, four drafts, and BF16 or FP8. It checks live outputs against a sliding-window reference, inspects the wrapper type, then changes sequence lengths and replays a captured CUDA graph. Measure serving latency separately on the selected backend.

### PR #68006 - [Refactor] Use `FULL` instead of `NONE` during MR V2 full-graph capture

- Link: https://github.com/vllm-project/vllm/pull/68006
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/model.py`; associated commits `1934f186eddb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +17/-22, 130 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/nvidia/model.py` modified +1/-2 (3 lines); hunks: -104,8 +104,7; symbols: _can_fuse_decode_aux, touching `_can_fuse_decode_aux`.
- Code diff details:
  - `vllm/models/step5/nvidia/model.py` modified +1/-2 (3 lines); hunks: -104,8 +104,7; symbols: _can_fuse_decode_aux
- Key code excerpts:

```diff
diff -- vllm/models/step5/nvidia/model.py
@@ -104,8 +104,7 @@
-    # mutations out of those PIECEWISE segments. MRV2 captures FULL graphs
-    # with runtime_mode=NONE, which is also the eager/warmup mode.
+    # mutations out of those PIECEWISE segments.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/nvidia/model.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/step5/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67443 - [Docs][ROCm] Add Step-5-Preview recipe for MI325X and MI355X

- Link: https://github.com/vllm-project/vllm/pull/67443
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/stepfun-ai/Step-5-Preview.yaml`; associated commits `9e46474a7f5c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +65/-2, 109 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/stepfun-ai/Step-5-Preview.yaml` modified +65/-2 (67 lines); hunks: -4,7 +4,7 @@ meta:; -14,10 +14,14 @@ meta:.
- Code diff details:
  - `recipes/models/stepfun-ai/Step-5-Preview.yaml` modified +65/-2 (67 lines); hunks: -4,7 +4,7 @@ meta:; -14,10 +14,14 @@ meta:
- Key code excerpts:

```diff
diff -- recipes/models/stepfun-ai/Step-5-Preview.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-10-15
+  date_updated: 2026-11-13
@@ -14,10 +14,14 @@ meta:
+    mi325x: verified
+    mi355x: verified
-  docker_image: "vllm/vllm-openai:step-5-preview"
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/stepfun-ai/Step-5-Preview.yaml` modified +65/-2
- Risk and verification: The matched documentation or recipe is in `recipes/models/stepfun-ai/Step-5-Preview.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #71578 - [Rust Frontend] Match Qwen3 Coder tool-call wrappers by token identity

- Link: https://github.com/vllm-project/vllm/pull/71578
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/step5.rs`; associated commits `4b1b112cdd65`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +347/-113, 961 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/parser/src/tool/step5.rs` modified +4/-4 (8 lines); hunks: -11,8 +11,8 @@ mod structural_tag;; -24,9 +24,9 @@ pub struct Step5ToolParser {.
- Code diff details:
  - `rust/src/parser/src/tool/step5.rs` modified +4/-4 (8 lines); hunks: -11,8 +11,8 @@ mod structural_tag;; -24,9 +24,9 @@ pub struct Step5ToolParser {
- Key code excerpts:

```diff
diff -- rust/src/parser/src/tool/step5.rs
@@ -11,8 +11,8 @@ mod structural_tag;
-    first_tool_call_start: "<tool_call>",
-    next_tool_call_start: "<tool_call>",
+    first_tool_call_framing: "",
+    next_tool_call_framing: "",
@@ -24,9 +24,9 @@ pub struct Step5ToolParser {
-    fn create(tools: &[Tool], _tokenizer: DynTokenizer) -> Result<Box<dyn ToolParser>> {
```

- Extracted files (not manually reviewed):
  - other: `rust/src/parser/src/tool/step5.rs` modified +4/-4
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #71798 - [Rust Frontend] Force Qwen Coder family tool-call markers as tokens in the output grammar

- Link: https://github.com/vllm-project/vllm/pull/71798
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/tests/grammar_replay/Step-5-Preview.json`, `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt`, `rust/src/parser/src/tool/step5.rs`; associated commits `2c21c021a1d5`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 16 files, +1168/-702, 2393 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/tests/grammar_replay/Step-5-Preview.json` modified +303/-170 (473 lines); hunks: -20,75 +20,113; -118,75 +156,113; `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt` modified +38/-10 (48 lines); hunks: -1,21 +1,41; -26,7 +46,15 @@ sequence; `rust/src/parser/src/tool/step5.rs` modified +10/-5 (15 lines); hunks: -2,11 +2,12; -15,6 +16,7 @@ const STEP5_CONFIG: QwenCoderConfig = QwenCoderConfig {.
- Code diff details:
  - `rust/src/chat/tests/grammar_replay/Step-5-Preview.json` modified +303/-170 (473 lines); hunks: -20,75 +20,113; -118,75 +156,113
  - `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt` modified +38/-10 (48 lines); hunks: -1,21 +1,41; -26,7 +46,15 @@ sequence
  - `rust/src/parser/src/tool/step5.rs` modified +10/-5 (15 lines); hunks: -2,11 +2,12; -15,6 +16,7 @@ const STEP5_CONFIG: QwenCoderConfig = QwenCoderConfig {
- Key code excerpts:

```diff
diff -- rust/src/chat/tests/grammar_replay/Step-5-Preview.json
@@ -20,75 +20,113 @@
-              "type": "triggered_tags",
-              "triggers": [
-                "<tool_call>\n<function="
+              "type": "token_triggered_tags",
+              "trigger_tokens": [
+                "<tool_call>"
diff -- rust/src/chat/tests/grammar_replay/Step-5-Preview.txt
@@ -1,21 +1,41 @@
-  triggered_tags [`<tool_call>\n<function=`] excluding [`<think>`, `</think>`]
-    tag `<tool_call>\n<function=get_weather>\n` qwen_xml({ location: string }) `\n</function>\n</tool_call>`
-    tag `<tool_call>\n<function=add>\n` qwen_xml({ y: number, x: number, items: string[] }) `\n</function>\n</tool_call>`
+  token_triggered_tags [`<tool_call>`] excluding [`<think>`, `</think>`]
+    tag token `<tool_call>` .. token `</tool_call>`
+      sequence
diff -- rust/src/parser/src/tool/step5.rs
@@ -2,11 +2,12 @@
```

- Extracted files (not manually reviewed):
  - tests: `rust/src/chat/tests/grammar_replay/Step-5-Preview.json` modified +303/-170; `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt` modified +38/-10
  - other: `rust/src/parser/src/tool/step5.rs` modified +10/-5
- Risk and verification: The selected diff files include tests in `rust/src/chat/tests/grammar_replay/Step-5-Preview.json`, `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71799 - [Rust Frontend] Match delimited reasoning delimiters as tokens in the output grammar

- Link: https://github.com/vllm-project/vllm/pull/71799
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/tests/grammar_replay/Step-5-Preview.json`, `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt`; associated commits `82401714cf0c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 29 files, +1074/-613, 2565 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/tests/grammar_replay/Step-5-Preview.json` modified +70/-45 (115 lines); hunks: -9,15 +9,20; -145,15 +150,20; `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt` modified +15/-5 (20 lines); hunks: -1,6 +1,8; -15,7 +17,9 @@ sequence; `rust/src/parser/src/reasoning/delimited.rs` modified +29/-11 (40 lines); hunks: -95,6 +95,7 @@ impl DelimitedReasoningParserBuilder {; -129,6 +130,7 @@ pub(crate) struct DelimitedReasoningParser {.
- Code diff details:
  - `rust/src/chat/tests/grammar_replay/Step-5-Preview.json` modified +70/-45 (115 lines); hunks: -9,15 +9,20; -145,15 +150,20
  - `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt` modified +15/-5 (20 lines); hunks: -1,6 +1,8; -15,7 +17,9 @@ sequence
  - `rust/src/parser/src/reasoning/delimited.rs` modified +29/-11 (40 lines); hunks: -95,6 +95,7 @@ impl DelimitedReasoningParserBuilder {; -129,6 +130,7 @@ pub(crate) struct DelimitedReasoningParser {
- Key code excerpts:

```diff
diff -- rust/src/chat/tests/grammar_replay/Step-5-Preview.json
@@ -9,15 +9,20 @@
-              "type": "tag",
-              "begin": "",
-              "content": {
-                "type": "any_text",
-                "excludes": [],
-                "max_tokens": null,
diff -- rust/src/chat/tests/grammar_replay/Step-5-Preview.txt
@@ -1,6 +1,8 @@
-  tag `` text `</think>`
+  sequence
+    tokens excluding [`</think>`]
+    token `</think>`
@@ -15,7 +17,9 @@ sequence
-  tag `` text `</think>`
diff -- rust/src/parser/src/reasoning/delimited.rs
@@ -95,6 +95,7 @@ impl DelimitedReasoningParserBuilder {
```

- Extracted files (not manually reviewed):
  - tests: `rust/src/chat/tests/grammar_replay/Step-5-Preview.json` modified +70/-45; `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt` modified +15/-5
  - runtime: `rust/src/parser/src/reasoning/delimited.rs` modified +29/-11
- Risk and verification: The selected diff files include tests in `rust/src/chat/tests/grammar_replay/Step-5-Preview.json`, `rust/src/chat/tests/grammar_replay/Step-5-Preview.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72092 - [Refactor][Models] Remove dead code from modeling files

- Link: https://github.com/vllm-project/vllm/pull/72092
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/model.py`; associated commits `b0372ea0b95e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 130 files, +54/-799, 2348 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/cpu/model.py` modified +0/-6 (6 lines); hunks: -12,7 +12,6; -186,13 +185,8 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/inkling/amd/model.py` modified +0/-6 (6 lines); hunks: -383,9 +383,6 @@ def _build(; -665,6 +662,3 @@ def _iter_loadable_weights() -> Iterable[tuple[str, torch.Te...; symbols: _build, _iter_loadable_weights, touching `_build, _iter_loadable_weights`; `vllm/models/inkling/nvidia/model.py` modified +0/-6 (6 lines); hunks: -423,9 +423,6 @@ def _build(; -702,6 +699,3 @@ def _iter_loadable_weights() -> Iterable[tuple[str, torch.Te...; symbols: _build, _iter_loadable_weights, touching `_build, _iter_loadable_weights`; `vllm/models/kimi_k3/amd/model.py` modified +0/-6 (6 lines); hunks: -141,7 +141,6 @@ def __init__(; -231,11 +230,6 @@ def compute_logits(self, hidden_states: torch.Tensor, **kwa...; symbols: __init__, _maybe_ignore_quant_config, compute_logits, get_model_state_cls, touching `__init__, _maybe_ignore_quant_config, compute_logits`.
- Code diff details:
  - `vllm/models/deepseek_v4/cpu/model.py` modified +0/-6 (6 lines); hunks: -12,7 +12,6; -186,13 +185,8 @@ def __init__(; symbols: __init__
  - `vllm/models/inkling/amd/model.py` modified +0/-6 (6 lines); hunks: -383,9 +383,6 @@ def _build(; -665,6 +662,3 @@ def _iter_loadable_weights() -> Iterable[tuple[str, torch.Te...; symbols: _build, _iter_loadable_weights
  - `vllm/models/inkling/nvidia/model.py` modified +0/-6 (6 lines); hunks: -423,9 +423,6 @@ def _build(; -702,6 +699,3 @@ def _iter_loadable_weights() -> Iterable[tuple[str, torch.Te...; symbols: _build, _iter_loadable_weights
  - `vllm/models/kimi_k3/amd/model.py` modified +0/-6 (6 lines); hunks: -141,7 +141,6 @@ def __init__(; -231,11 +230,6 @@ def compute_logits(self, hidden_states: torch.Tensor, **kwa...; symbols: __init__, _maybe_ignore_quant_config, compute_logits, get_model_state_cls
  - `vllm/models/kimi_k3/nvidia/model.py` modified +0/-6 (6 lines); hunks: -1871,7 +1871,6 @@ def __init__(; -2149,11 +2148,6 @@ def compute_logits(self, hidden_states: torch.Tensor, **k...; symbols: __init__, process_weights_after_loading, compute_logits, get_model_state_cls
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/cpu/model.py
@@ -12,7 +12,6 @@
-    get_tensor_model_parallel_rank,
@@ -186,13 +185,8 @@ def __init__(
-        self.tp_rank = get_tensor_model_parallel_rank()
-        self.n_local_experts = config.n_routed_experts // self.tp_size
-        self.experts_start_idx = self.tp_rank * self.n_local_experts
-        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
diff -- vllm/models/inkling/amd/model.py
@@ -383,9 +383,6 @@ def _build(
-        # Read by the MRV2 runner to publish per-request short-conv metadata.
-        # Short convolution is intrinsic to Inkling, so this is always set.
-        self.uses_sconv = True
@@ -665,6 +662,3 @@ def _iter_loadable_weights() -> Iterable[tuple[str, torch.Tensor]]:
-EntryClass = [InklingForCausalLM, InklingForConditionalGeneration]
diff -- vllm/models/inkling/nvidia/model.py
@@ -423,9 +423,6 @@ def _build(
-        # Read by the MRV2 runner to publish per-request short-conv metadata.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/cpu/model.py` modified +0/-6; `vllm/models/inkling/amd/model.py` modified +0/-6; `vllm/models/inkling/nvidia/model.py` modified +0/-6; `vllm/models/kimi_k3/amd/model.py` modified +0/-6; `vllm/models/kimi_k3/nvidia/model.py` modified +0/-6; `vllm/models/deepseek_v4/amd/model.py` modified +0/-5
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4/cpu/model.py`, `vllm/models/inkling/amd/model.py`, `vllm/models/inkling/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72173 - [Rust Frontend] Select parsers through a `ModelRegistry`

- Status/date: merged / 2026-12-07T11:10:20Z

The Rust frontend resolves the model's parser selection through a shared registry instead of duplicating model-to-parser decisions at the call sites. Check explicit overrides, default resolution and the exposed support of each API route. A family listed inside a registry test is not itself a new model implementation.

`use crate::registry::ModelRegistry;` · [Changed source: `rust/src/chat/src/backend/hf.rs`](https://github.com/vllm-project/vllm/blob/515a23cd7596df71dd6549451fc83a01e0dd39f3/rust/src/chat/src/backend/hf.rs) · [Full patch, 6,560 lines, 92 files, +1882/−1357](https://github.com/vllm-project/vllm/pull/72173/files)

### PR #65410 - [ROCm][Step5] Give the CSA prefill indexer its own ROCm kernel, with native fnuz FP8 MFMA on gfx942

- Link: https://github.com/vllm-project/vllm/pull/65410
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/step5/test_amd_csa_indexer_scores.py`, `vllm/models/step5/amd/csa_attention.py`, `vllm/models/step5/amd/ops/indexer_scores.py`; associated commits `05574f85bfc3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +289/-5, 331 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/step5/amd/ops/indexer_scores.py` added +141/-0 (141 lines); hunks: -0,0 +1,141; symbols: _paged_scores_kernel, paged_mqa_logits, touching `_paged_scores_kernel, paged_mqa_logits`; `tests/models/step5/test_amd_csa_indexer_scores.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _fp8_bytes, _reference, test_scores_match_float64_on_scrambled_pages, test_scores_exact_on_every_fp8_byte_pair, touching `_fp8_bytes, _reference, test_scores_match_float64_on_scrambled_pages`; `vllm/models/step5/amd/csa_attention.py` modified +3/-5 (8 lines); hunks: -11,6 +11,7; -20,10 +21,7; symbols: step5_csa_attention, touching `step5_csa_attention`.
- Code diff details:
  - `vllm/models/step5/amd/ops/indexer_scores.py` added +141/-0 (141 lines); hunks: -0,0 +1,141; symbols: _paged_scores_kernel, paged_mqa_logits
  - `tests/models/step5/test_amd_csa_indexer_scores.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _fp8_bytes, _reference, test_scores_match_float64_on_scrambled_pages, test_scores_exact_on_every_fp8_byte_pair
  - `vllm/models/step5/amd/csa_attention.py` modified +3/-5 (8 lines); hunks: -11,6 +11,7; -20,10 +21,7; symbols: step5_csa_attention
- Key code excerpts:

```diff
diff -- vllm/models/step5/amd/ops/indexer_scores.py
@@ -0,0 +1,141 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Step-5 CSA prefill indexer scores from packed FP8 summary pages on ROCm."""
+import torch
+from vllm.platforms import current_platform
+from vllm.triton_utils import tl, triton
diff -- tests/models/step5/test_amd_csa_indexer_scores.py
@@ -0,0 +1,112 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""ROCm Step-5 CSA prefill indexer scores vs a float64 reference."""
+import pytest
+import torch
+from vllm.models.step5.amd.ops.indexer_scores import paged_mqa_logits
diff -- vllm/models/step5/amd/csa_attention.py
@@ -11,6 +11,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/step5/amd/ops/indexer_scores.py` added +141/-0; `vllm/models/step5/amd/csa_attention.py` modified +3/-5
  - tests: `tests/models/step5/test_amd_csa_indexer_scores.py` added +112/-0
- Risk and verification: The selected diff files include tests in `tests/models/step5/test_amd_csa_indexer_scores.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72131 - [PP] Send sequence-parallel shards between stages for DeepSeek-V3.2/V4/V4.1, MiniMax-M3 and Step5

- Status/date: merged / 2026-12-08T01:25:01Z

With pipeline and sequence parallelism together, later PP stages could process residuals with the wrong row ownership. The NVIDIA implementations now handle shard creation at the appropriate stages, size intermediates accordingly and gather at final boundaries, including auxiliary hidden taps. Compare PP/TP output on padded token counts and with speculative taps enabled.

`packed = sp_all_gather(torch.cat(aux_hidden_states, dim=-1))` · [Changed source: `vllm/models/minimax_m3/nvidia/model.py`](https://github.com/vllm-project/vllm/blob/52c991bb36283d6303f00d8cbea034c57d0eb0ab/vllm/models/minimax_m3/nvidia/model.py) · [Full patch, 382 lines, 6 files, +73/−54](https://github.com/vllm-project/vllm/pull/72131/files)

### PR #69031 - [Quantization][KV Cache] support NVFP4 KV cache for full attention + FP8 for sliding-window layers

- Link: https://github.com/vllm-project/vllm/pull/69031
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/step5/test_csa_tail_ring_block_size.py`; associated commits `e72bba74b8bf`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +383/-10, 637 patch lines available.

- `tests/models/step5/test_csa_tail_ring_block_size.py` modified +1/-0 (1 lines); hunks: -88,6 +88,7 @@ def test_block_size_fits_tail_ring(; symbols: test_block_size_fits_tail_ring
- `vllm/model_executor/layers/attention/attention.py` modified +10/-2 (12 lines); hunks: -330,6 +330,13 @@ def __init__(; -684,8 +691,9 @@ def get_kv_cache_config(self, vllm_config: VllmConfig) -> KV...; symbols: __init__, get_kv_cache_config
- `vllm/model_executor/warmup/flashinfer_autotune_cache.py` modified +6/-0 (6 lines); hunks: -32,6 +32,12 @@ def _normalize_cache_config_for_hash(cache_config: CacheConfi...; symbols: _normalize_cache_config_for_hash
- `vllm/config/cache.py` modified +43/-3 (46 lines); hunks: -65,6 +65,10 @@ def _layout_from_name(layout_name: str) -> KVCacheLayout:; -173,6 +177,15 @@ def is_known_kv_cache_dtype(name: str) -> bool:; symbols: _layout_from_name, is_known_kv_cache_dtype, device_memory_utilization, _apply_block_size_default
- `vllm/v1/worker/gpu/attn_utils.py` modified +27/-0 (27 lines); hunks: -15,6 +15,7; -52,6 +53,8; symbols: AttentionCGSupportInfo, get_kv_cache_layer_configs, warn_if_kv_cache_dtype_recipe_unused, get_shared_kv_cache_layers
- `vllm/platforms/interface.py` modified +18/-2 (20 lines); hunks: -836,7 +836,10 @@ def update_block_size_for_backend(cls, vllm_config: "VllmCo...; -930,6 +933,14 @@ def per_token_page_bytes(dtype: "torch.dtype", cache_dtype:...; symbols: update_block_size_for_backend, per_token_page_bytes
- `vllm/v1/attention/backends/flashinfer.py` modified +7/-1 (8 lines); hunks: -103,6 +103,7; -1389,7 +1390,12 @@ def __init__(; symbols: __init__, _resolve_cache_dtype
- `vllm/preload/protocol.py` modified +2/-0 (2 lines); hunks: -353,6 +353,7 @@ class WeightCacheKey:; -423,6 +424,7 @@ def from_model_config(; symbols: WeightCacheKey, from_model_config

```diff
diff -- tests/models/step5/test_csa_tail_ring_block_size.py
@@ -88,6 +88,7 @@ def test_block_size_fits_tail_ring(
+            sliding_window_cache_dtype=None,
diff -- vllm/model_executor/layers/attention/attention.py
@@ -330,6 +330,13 @@ def __init__(
+        if (
+            cache_config is not None
+            and sliding_window is not None
+            and cache_config.sliding_window_cache_dtype is not None
+        ):
+            kv_cache_dtype = cache_config.sliding_window_cache_dtype
diff -- vllm/model_executor/warmup/flashinfer_autotune_cache.py
@@ -32,6 +32,12 @@ def _normalize_cache_config_for_hash(cache_config: CacheConfig) -> CacheConfig:
+    # replace() drops init=False fields; this one selects different kernels.
+    object.__setattr__(
+        normalized,
+        "sliding_window_cache_dtype",
+        cache_config.sliding_window_cache_dtype,
```

### PR #72808 - [KV Connector] Support LMCacheMPConnector for Step5 Preview

- Link: https://github.com/vllm-project/vllm/pull/72808
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/stepfun-ai/Step-5-Preview.yaml`, `vllm/models/step5/nvidia/model.py`; associated commits `ae51dc2470b8`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +4/-4, 27 patch lines available.

- `vllm/models/step5/nvidia/model.py` modified +3/-3 (6 lines); hunks: -319,14 +319,14 @@ def _verify_step5_dsa_kv_transfer_compatibility(vllm_confi...; symbols: _verify_step5_dsa_kv_transfer_compatibility
- `recipes/models/stepfun-ai/Step-5-Preview.yaml` modified +1/-1 (2 lines); hunks: -91,7 +91,7 @@ variants:

```diff
diff -- vllm/models/step5/nvidia/model.py
@@ -319,14 +319,14 @@ def _verify_step5_dsa_kv_transfer_compatibility(vllm_config: VllmConfig) -> None
-        c.kv_connector == "MooncakeStoreConnector"
+        c.kv_connector in ("MooncakeStoreConnector", "LMCacheMPConnector")
-            "MooncakeStoreConnector, or by NixlConnector with CUDA buffers, "
-            "directly or under a MultiConnector."
+            "MooncakeStoreConnector, LMCacheMPConnector, or NixlConnector "
+            "with CUDA buffers, directly or under a MultiConnector."
diff -- recipes/models/stepfun-ai/Step-5-Preview.yaml
@@ -91,7 +91,7 @@ variants:
-  lmcache: unsupported
+  lmcache: verified
```

### PR #74234 - [LoRA][Model Loader] Reload LoRA-wrapped models by checkpoint names

- Link: https://github.com/vllm-project/vllm/pull/74234
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/nvidia/model.py`; associated commits `c1429b883edf`
- Generated inventory (not a manual audit): GitHub files API, 25 files, +131/-226, 865 patch lines available.

- `vllm/models/glm5next/common/model.py` modified +4/-21 (25 lines); hunks: -1171,10 +1171,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; -1228,10 +1224,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; symbols: load_weights, _fused_shared_expert_name, _lora_base_layer_name, _find_unique_weight_name
- `vllm/models/deepseek_v4/nvidia/model.py` modified +0/-20 (20 lines); hunks: -1138,11 +1138,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; -1189,13 +1184,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; symbols: load_weights, _make_deepseek_v4_weights_mapper
- `vllm/models/deepseek_v4/xpu/model.py` modified +0/-20 (20 lines); hunks: -1157,11 +1157,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; -1208,13 +1203,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; symbols: load_weights, _make_deepseek_v4_weights_mapper
- `vllm/models/deepseek_v41/amd/model.py` modified +0/-20 (20 lines); hunks: -1444,11 +1444,6 @@ def _resolve_param_name(name: str) -> str:; -1497,13 +1492,6 @@ def _resolve_param_name(name: str) -> str:; symbols: _resolve_param_name, _make_deepseek_v4_weights_mapper
- `vllm/models/deepseek_v41/nvidia/model.py` modified +0/-20 (20 lines); hunks: -1692,11 +1692,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; -1745,13 +1740,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; symbols: load_weights, _make_deepseek_v4_weights_mapper
- `vllm/models/step5/nvidia/model.py` modified +3/-7 (10 lines); hunks: -2203,26 +2203,22 @@ def load_weights(self, weights: Iterable[tuple[str, torc...; symbols: load_weights
- `vllm/models/hy_v4/amd/model.py` modified +1/-4 (5 lines); hunks: -529,10 +529,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- `vllm/models/hy_v4/nvidia/model.py` modified +1/-4 (5 lines); hunks: -593,10 +593,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights

```diff
diff -- vllm/models/glm5next/common/model.py
@@ -1171,10 +1171,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                if name_mapped not in params_dict:
-                    wrapped = _lora_base_layer_name(name_mapped)
-                    if wrapped in params_dict:
-                        name_mapped = wrapped
@@ -1228,10 +1224,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                    if name not in params_dict:
diff -- vllm/models/deepseek_v4/nvidia/model.py
@@ -1138,11 +1138,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                if name not in params_dict:
-                    head, _, leaf = name.rpartition(".")
-                    suffixed = f"{head}.base_layer.{leaf}"
-                    if suffixed in params_dict:
-                        name = suffixed
@@ -1189,13 +1184,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
diff -- vllm/models/deepseek_v4/xpu/model.py
@@ -1157,11 +1157,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
```

### PR #74873 - [Rust Frontend] Carry `DecodedText` through the tool and unified parsers

- Link: https://github.com/vllm-project/vllm/pull/74873
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/parser/src/tool/step5.rs`; associated commits `6fb37ae06061`
- Generated inventory (not a manual audit): GitHub files API, 59 files, +652/-418, 3194 patch lines available.

- `rust/src/parser/src/tool/step5.rs` modified +1/-1 (2 lines); hunks: -53,7 +53,7 @@ impl ToolParser for Step5ToolParser {
- `rust/src/tokenizer/src/incremental/attribution.rs` modified +71/-9 (80 lines); hunks: -21,6 +21,16 @@ impl TokenAnchor {; -68,7 +78,10 @@ impl DecodedText {
- `rust/src/tokenizer/src/incremental/attribution/tests.rs` modified +37/-1 (38 lines); hunks: -286,6 +286,42 @@ fn decoded_text_drain_prefix_preserves_order_across_anchor_...; -312,7 +348,7 @@ fn decoded_text_drain_prefix_then_append_reconstructs_origin...
- `rust/src/parser/src/reasoning/delimited.rs` modified +2/-2 (4 lines); hunks: -283,7 +283,7 @@ impl DelimitedReasoningParser {; -322,7 +322,7 @@ impl DelimitedReasoningParser {
- `rust/src/parser/src/reasoning/minimax_m3.rs` modified +2/-2 (4 lines); hunks: -56,7 +56,7 @@ impl MiniMaxM3ReasoningParser {; -104,7 +104,7 @@ impl ReasoningParser for MiniMaxM3ReasoningParser {
- `rust/src/parser/src/reasoning/mod.rs` modified +2/-2 (4 lines); hunks: -95,7 +95,7 @@ impl ReasoningDelta {; -109,7 +109,7 @@ impl ReasoningDelta {
- `rust/src/tokenizer/src/incremental/tests.rs` modified +1/-1 (2 lines); hunks: -169,7 +169,7 @@ fn flush_without_push_token_does_not_leak_prompt() {

```diff
diff -- rust/src/parser/src/tool/step5.rs
@@ -53,7 +53,7 @@ impl ToolParser for Step5ToolParser {
-    fn reset(&mut self) -> String {
+    fn reset(&mut self) -> DecodedText {
diff -- rust/src/tokenizer/src/incremental/attribution.rs
@@ -21,6 +21,16 @@ impl TokenAnchor {
+    /// Whether the token belongs to the prefix `[0, len)`: a visible token
+    /// whose first byte lies inside it, or a zero-width token at or before
+    /// `len`.
+    fn is_before(self, len: u32) -> bool {
+        match self {
+            Self::Visible { byte_offset } => byte_offset < len,
diff -- rust/src/tokenizer/src/incremental/attribution/tests.rs
@@ -286,6 +286,42 @@ fn decoded_text_drain_prefix_preserves_order_across_anchor_kinds() {
+/// `prefix`, `append_prefix` and `discard_prefix` split as `drain_prefix`
+/// does.
+#[test]
+fn decoded_text_copied_and_discarded_prefixes_match_drain_prefix() {
```

### PR #77097 - [Model] Pass embed_tokens prefix to VocabParallelEmbedding across models and MTP heads

- Link: https://github.com/vllm-project/vllm/pull/77097
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/step5/amd/model.py`, `vllm/models/step5/amd/mtp.py`, `vllm/models/step5/nvidia/model.py`, `vllm/models/step5/nvidia/mtp.py`; associated commits `bec78a7df777`
- Generated inventory (not a manual audit): GitHub files API, 22 files, +26/-2, 182 patch lines available.

- `vllm/models/step5/amd/model.py` modified +3/-1 (4 lines); hunks: -642,7 +642,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- `vllm/models/step5/amd/mtp.py` modified +3/-1 (4 lines); hunks: -85,7 +85,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "...; symbols: __init__
- `vllm/model_executor/models/ernie_mtp.py` modified +1/-0 (1 lines); hunks: -111,6 +111,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- `vllm/model_executor/models/exaone4_5_mtp.py` modified +1/-0 (1 lines); hunks: -55,6 +55,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):; symbols: __init__
- `vllm/model_executor/models/exaone_moe_mtp.py` modified +1/-0 (1 lines); hunks: -52,6 +52,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):; symbols: __init__
- `vllm/model_executor/models/glm4_moe_lite_mtp.py` modified +1/-0 (1 lines); hunks: -186,6 +186,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- `vllm/model_executor/models/glm4_moe_mtp.py` modified +1/-0 (1 lines); hunks: -160,6 +160,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- `vllm/model_executor/models/glm_ocr_mtp.py` modified +1/-0 (1 lines); hunks: -128,6 +128,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__

```diff
diff -- vllm/models/step5/amd/model.py
@@ -642,7 +642,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-                config.vocab_size, config.hidden_size
+                config.vocab_size,
+                config.hidden_size,
+                prefix=maybe_prefix(prefix, "embed_tokens"),
diff -- vllm/models/step5/amd/mtp.py
@@ -85,7 +85,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-            config.vocab_size, config.hidden_size
+            config.vocab_size,
+            config.hidden_size,
+            prefix=maybe_prefix(prefix, "embed_tokens"),
diff -- vllm/model_executor/models/ernie_mtp.py
@@ -111,6 +111,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+            prefix=maybe_prefix(prefix, "embed_tokens"),
diff -- vllm/model_executor/models/exaone4_5_mtp.py
@@ -55,6 +55,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+            prefix=maybe_prefix(prefix, "embed_tokens"),
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
