# TensorRT-LLM DeepSeek V4.1 Model PR Optimization History

## Reviewed serving changes, 2026-12-07

For Flash NVFP4 on GB300, identify the rank layout of each worker before using a result. The [ModelingV2 change](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) routes 2, 8 or 32 ranks to a target selected for that role. The [cross-node stress case](https://github.com/NVIDIA/TensorRT-LLM/pull/22971) uses four ranks per worker and checks cancellation coverage and GSM8K after the load. The two cards below give the route predicates and acceptance criteria.

### Check CSA2 candidate consumers during model construction

Some V4.1 checkpoints publish candidate blocks from one layer, then narrow subsequent index layers to those blocks. Starting such a model on an unsupported GPU or with a missing sparse MQA implementation could reach an unusable consumer. The support-table edit in [TRT-LLM #23345](https://github.com/NVIDIA/TensorRT-LLM/pull/23345) shipped with a loader change. Merged 2026-12-04 10:33 UTC, two files, +23/−34. Reviewed the full 105-line diff in `modeling_deepseekv41.py` and `docs/source/models/supported-models.md`.

`_validate_candidate_prefilter` examines the lowered CSA2 layout in the constructor. A configured publisher with an actual consuming index layer triggers this check:

```python
missing = candidate_consumer_requirement(
    layout.index_heads, layout.index_head_dim, layout.candidate_block_size
)
```

If it returns a reason, construction raises `ValueError`. The December 7 implementation checks the SM100 family, sparse DeepGEMM MQA support and geometry. A publisher with no consumers skips that check. When the lowered layout lacks a publisher but the checkpoint requests one, the existing sequence-length limit still matters. Test these three layouts separately and record the backend and requested context length. [Pinned requirement](https://github.com/NVIDIA/TensorRT-LLM/blob/7a6a9d4fb7137f52e61e8f981620b260a0f1281d/tensorrt_llm/_torch/attention/backends/sparse/csa2/indexer.py)

### Compile the row counts that eager execution can actually reach

A warmup forward covers a few row counts. Other requests can select a different low-M GEMM tactic or mHC tile and trigger a first-use compile during serving. [TRT-LLM #22880](https://github.com/NVIDIA/TensorRT-LLM/pull/22880) moved these compiles into startup. Merged 2026-12-04 08:33 UTC, 12 files, +362/−43. Reviewed the full 711-line diff, including the decoder warmup, FP8 weight-read and linear modules, GEMM and mHC dispatchers, CSA2 metadata and four test files.

The linear warmup groups reachable rows by weight shape and uses the same tactic dispatch as execution. Its row bound includes attention-DP gathering. A computing speculative drafter can need more rows than target verification, so its warmup covers the whole supported range. On eager paths the tuned small-M race can remove rows owned by another kernel. The model also prewarms eligible BF16 mHC boundaries with and without post-update. CSA2 warmup exercises per-query context metadata for a short chunk after a long prefix.

```python
for tactic in {_bf16_tactic(m, n, k) for m in rows if 1 <= m <= max_m}:
    _bf16_kernels(n, k, tactic, TRTLLM_ENABLE_PDL)
```

The upstream SM100 test for a 4608 × 5120 weight records JIT cache misses, executes all supported row counts across the low/mid-M transition, and checks the counters again. Its mHC test crosses single-pass tile sizes and the stream/finalize boundary. When reproducing a latency spike, record cold startup separately and compare cache misses at the first request of each shape. [Pinned warmup caller](https://github.com/NVIDIA/TensorRT-LLM/blob/7a6a9d4fb7137f52e61e8f981620b260a0f1281d/tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py)

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tensorrt_llm/_torch/configs/deepseek_v41.py` | [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727), [#21438](https://github.com/NVIDIA/TensorRT-LLM/pull/21438), [#22414](https://github.com/NVIDIA/TensorRT-LLM/pull/22414), [#22866](https://github.com/NVIDIA/TensorRT-LLM/pull/22866) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/a2a_experts.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/common.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/engram_hash.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/__init__.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/__init__.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/weights.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/__init__.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/weights.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/modeling.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500), [#23592](https://github.com/NVIDIA/TensorRT-LLM/pull/23592) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/megamoe.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` | [#22291](https://github.com/NVIDIA/TensorRT-LLM/pull/22291), [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/weights.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23592](https://github.com/NVIDIA/TensorRT-LLM/pull/23592) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` | [#22291](https://github.com/NVIDIA/TensorRT-LLM/pull/22291), [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/attention/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/attention/csa2_compress_decode.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/engram/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/engram/engram_packed.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/moe/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/ops/moe/cute_dsl_moe_nvfp4.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/prefill_graphs.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/weights.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/attention.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py` | [#22291](https://github.com/NVIDIA/TensorRT-LLM/pull/22291), [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/weights.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/image_input.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/loaders.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/activation/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/activation/clamped_swiglu.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_bf16_lowm_proj.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_chunk_window.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_compress.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_compressor.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_consumer_schedule.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_decoder_replay.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_gen_fmha.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_candidates.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_decode.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_descriptors.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_packed.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_indexer_split_row.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_logits_schedule.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_mxfp8_linear.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_o_projection.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_pack_rows.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_q_norm.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_query_gemm_rope.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23592](https://github.com/NVIDIA/TensorRT-LLM/pull/23592) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_remote_tail.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_rms_norm_mxfp8.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_rope.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_rows_io.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_shared_stage.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_sparse_attn.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_sparse_context.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792), [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_sparse_decode.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_staged_context.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_store_rows.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_swa_slots.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/comm/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/comm/engine_comm.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/embedding/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/embedding/token_embedding.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/engram/__init__.py` | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) |
| `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/engram/engram_adp_exchange.py` | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) |
| ... | 191 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8) on 2026-12-12
- Git-traced PRs: 52
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 52
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-11 | [#19727](https://github.com/NVIDIA/TensorRT-LLM/pull/19727) | merged | [TRTLLM-16621][feat] Support DeepSeek-V4.1-Flash | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` |
| 2026-10-14 | [#20071](https://github.com/NVIDIA/TensorRT-LLM/pull/20071) | merged | [TRTLLM-14620][feat] Integrate calibrated DSpark confidence scoring | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` |
| 2026-10-19 | [#20134](https://github.com/NVIDIA/TensorRT-LLM/pull/20134) | merged | [TRTLLM-15766][refactor] Decouple decoder tests from private methods and split DecoderRunner by phase | `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py`, `tensorrt_llm/_torch/models/modeling_multimodal_utils.py` |
| 2026-10-22 | [#20232](https://github.com/NVIDIA/TensorRT-LLM/pull/20232) | merged | [None][chore] Mass merge release/1.3 branch back to main | `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`, `tensorrt_llm/_torch/configs/nemotron_h.py`, `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` |
| 2026-10-22 | [#20680](https://github.com/NVIDIA/TensorRT-LLM/pull/20680) | merged | [None][test] Add Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash and GLM-5.3-Flash perf-sanity cases; reset perf-sanity timeouts | `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` |
| 2026-10-26 | [#20391](https://github.com/NVIDIA/TensorRT-LLM/pull/20391) | merged | [TRTLLM-14477][refactor] unify multimodal request data and item metadata | `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`, `tensorrt_llm/inputs/multimodal.py`, `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` |
| 2026-10-27 | [#21051](https://github.com/NVIDIA/TensorRT-LLM/pull/21051) | merged | [None][fix] DeepSeek renderers: tools join the leading system message; V4.1 renders developer as system | `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` |
| 2026-10-28 | [#21080](https://github.com/NVIDIA/TensorRT-LLM/pull/21080) | merged | [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases | `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` |
| 2026-10-30 | [#21053](https://github.com/NVIDIA/TensorRT-LLM/pull/21053) | merged | [None][fix] Responses: a reasoning object turns thinking on; DeepSeek-V4.1 takes OpenAI effort levels | `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` |
| 2026-10-30 | [#21088](https://github.com/NVIDIA/TensorRT-LLM/pull/21088) | merged | [None][feat] Support layer and buffer reuse policies for attention and SSM | `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp`, `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp` |
| 2026-10-30 | [#21104](https://github.com/NVIDIA/TensorRT-LLM/pull/21104) | merged | [None][fix] DeepSeek-V4.1: namespaced Responses tools and calls in the checkpoint's form | `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` |
| 2026-10-30 | [#20769](https://github.com/NVIDIA/TensorRT-LLM/pull/20769) | merged | [None][fix] Run DeepSeek-V4.1-Flash on SM120 | `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`, `tensorrt_llm/_torch/modules/linear.py`, `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` |
| 2026-11-03 | [#20078](https://github.com/NVIDIA/TensorRT-LLM/pull/20078) | merged | [TRTLLM-14620][feat] Enable opt-in DSpark decode confidence scheduling | `tensorrt_llm/_torch/models/modeling_dspark_v41.py` |
| 2026-11-04 | [#21063](https://github.com/NVIDIA/TensorRT-LLM/pull/21063) | merged | [None][test] Add coverage for DeepseekV41ForConditionalGeneration | `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` |
| 2026-11-10 | [#21067](https://github.com/NVIDIA/TensorRT-LLM/pull/21067) | merged | [None][feat] Rubin merge back: MLA, DSpark, DWDP, Helix | `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tensorrt_llm/_torch/models/modeling_dspark.py`, `tensorrt_llm/_torch/models/modeling_dflash.py` |
| 2026-11-12 | [#21976](https://github.com/NVIDIA/TensorRT-LLM/pull/21976) | merged | [None][chore] Follow-ups for #21067 review comments | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` |
| 2026-11-13 | [#22006](https://github.com/NVIDIA/TensorRT-LLM/pull/22006) | merged | [None][infra] Extend advisory Pyrefly coverage to tests | `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` |
| 2026-11-14 | [#21438](https://github.com/NVIDIA/TensorRT-LLM/pull/21438) | merged | [TRTLLM-16622][feat] DeepSeek-V4.1: Perf optimizations for DS-V4.1-Flash-NVFP4 | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/models/deepseek_v41_processor.py` |
| 2026-11-15 | [#21778](https://github.com/NVIDIA/TensorRT-LLM/pull/21778) | merged | [TRTLLM-14954][feat] Add MoeConfig.tactic to pin a MoE implementation by its id | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` |
| 2026-11-16 | [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802) | merged | [None][feat] Let users choose the attention backend for each multimodal encoder | `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` |
| 2026-11-18 | [#22022](https://github.com/NVIDIA/TensorRT-LLM/pull/22022) | merged | [None][fix] Enable draft_len_schedule for dspark | `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`, `tensorrt_llm/_torch/speculative/dspark.py`, `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` |
| 2026-11-18 | [#22414](https://github.com/NVIDIA/TensorRT-LLM/pull/22414) | merged | [TRTLLM-16622][feat] DeepSeek-V4.1: MXFP4 Engram tables | `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-11-18 | [#22360](https://github.com/NVIDIA/TensorRT-LLM/pull/22360) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: mHC split boundaries and coefficient kernels for decode batches | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-18 | [#22336](https://github.com/NVIDIA/TensorRT-LLM/pull/22336) | merged | [TRTLLM-17681][test] Select MoE implementations by tactic in tests | `tests/integration/defs/test_deepseek_v41_ced.py`, `tests/integration/defs/deepseek_v41_serving.py`, `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` |
| 2026-11-18 | [#22364](https://github.com/NVIDIA/TensorRT-LLM/pull/22364) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: Engram decode hashes and history scatter in one launch, pair gathers and a prologue fork | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-11-20 | [#22355](https://github.com/NVIDIA/TensorRT-LLM/pull/22355) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: cheaper executor, scheduler and sampler host work per step | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-11-21 | [#22363](https://github.com/NVIDIA/TensorRT-LLM/pull/22363) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: MoE decode at attention TP with FC1-only TRTLLM-Gen runs, a CuTe DSL FC2, one-cluster routing and dynamic EP | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-23 | [#22352](https://github.com/NVIDIA/TensorRT-LLM/pull/22352) | merged | [TRTLLM-16622][feat] DeepSeek-V4.1: restore earlier encoder checkpoints without shortening prefix reuse (KVCacheManagerV2 OPTIONAL endpoints) | `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` |
| 2026-11-26 | [#22370](https://github.com/NVIDIA/TensorRT-LLM/pull/22370) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: steady decode-step prepare, row-bounded CSA2 page tables and cross-rank tactic merge | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-26 | [#22694](https://github.com/NVIDIA/TensorRT-LLM/pull/22694) | merged | [None][perf] Enable qualified SM107 DeepSeek-V4.1 decode paths | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-11-27 | [#22367](https://github.com/NVIDIA/TensorRT-LLM/pull/22367) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: mHC all-reduce boundaries | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-11-27 | [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333) | merged | [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests | `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` |
| 2026-11-30 | [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) | merged | [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks | `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` |
| 2026-12-01 | [#21052](https://github.com/NVIDIA/TensorRT-LLM/pull/21052) | merged | [TRTLLM-13419][perf] Batch multimodal encoder inputs across requests | `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`, `tensorrt_llm/_torch/models/deepseek_v41_vision.py` |
| 2026-12-01 | [#22368](https://github.com/NVIDIA/TensorRT-LLM/pull/22368) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: CSA2 small-M decode with keys-as-M direct decode, rotated-back output and projection prefetch | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-02 | [#22866](https://github.com/NVIDIA/TensorRT-LLM/pull/22866) | merged | [None][feat] BREAKING: Support V4.1 CTX DSpark with unified draft KV | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/configs/deepseek_v41.py` |
| 2026-12-04 | [#22880](https://github.com/NVIDIA/TensorRT-LLM/pull/22880) | merged | [https://nvbugs/7144939][fix] DeepSeek-V4.1: compile row-count-specialized kernels during warmup | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-04 | [#23345](https://github.com/NVIDIA/TensorRT-LLM/pull/23345) | merged | [https://nvbugs/7191154][docs] Clarify support for DS v4.1 Flash | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-05 | [#23330](https://github.com/NVIDIA/TensorRT-LLM/pull/23330) | merged | [https://nvbugs/7191627][fix] Restrict CuteDSL NVFP4 FC1 output zeroing to dense all-to-all layouts | `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`, `tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py`, `tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py` |
| 2026-12-07 | [#22792](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) | merged | [TRTLLM-18168][feat] DeepSeek-V4.1: Flash NVFP4 modeling_v2 targets | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` |
| 2026-12-07 | [#22971](https://github.com/NVIDIA/TensorRT-LLM/pull/22971) | merged | [TRTLLM-18337][test] Add multi-node DeepSeek V4.1 Flash stress coverage | `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`, `tests/integration/defs/deepseek_v41_gsm8k.py` |
| 2026-12-08 | [#22291](https://github.com/NVIDIA/TensorRT-LLM/pull/22291) | merged | [None][feat] Refuse modeling_v2 step targets for engine features they do not declare | `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` |
| 2026-12-08 | [#23187](https://github.com/NVIDIA/TensorRT-LLM/pull/23187) | merged | [None][perf] mHC: fuse lossless MoeSharedAdd and BF16 MoeCombinePlane into post-collapse norm | `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-09 | [#23592](https://github.com/NVIDIA/TensorRT-LLM/pull/23592) | merged | [https://nvbugs/7125228][fix] Prewarm CSA2 query_gemm_rope and FP8 fixup kernels during decoder warmup | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` |
| 2026-12-09 | [#23296](https://github.com/NVIDIA/TensorRT-LLM/pull/23296) | merged | [None][perf] SM103 mHC/Norm: integrate deduplicated 256-bit Q-Norm 80T, TopkReduce, mHC Coef and Cluster PostCollapseNorm | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` |
| 2026-12-10 | [#23124](https://github.com/NVIDIA/TensorRT-LLM/pull/23124) | merged | [None][perf] Shorten decode CUDA graph capture at startup | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py` |
| 2026-12-10 | [#23591](https://github.com/NVIDIA/TensorRT-LLM/pull/23591) | merged | [TRTLLM-18601][fix] Fix GB300 post-merge MPI root launch and _precision import in DeepSeek-V4.1 tests | `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` |
| 2026-12-10 | [#23481](https://github.com/NVIDIA/TensorRT-LLM/pull/23481) | merged | [TRTLLM-18336][test] Add GLM-5.3-Flash multinode stress coverage | `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` |
| 2026-12-10 | [#22371](https://github.com/NVIDIA/TensorRT-LLM/pull/22371) | merged | [TRTLLM-16622][perf] DeepSeek-V4.1: DSpark draft with a vocabulary-split head, stage-0 token table, Markov chain and draft MoE | `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tensorrt_llm/_torch/speculative/dspark_v41.py` |
| 2026-12-10 | [#23299](https://github.com/NVIDIA/TensorRT-LLM/pull/23299) | merged | [None][perf] Blackwell MoE: integrate SM103 Low-M tcgen05 FC1/FC2 kernels and M-way parallel Split-K route-quant | `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` |
| 2026-12-11 | [#23500](https://github.com/NVIDIA/TensorRT-LLM/pull/23500) | merged | [TRTLLM-18168][feat] DeepSeek-V4.1 modeling_v2: multimodal, bounded replay on generation, and default target | `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` |
| 2026-12-11 | [#23635](https://github.com/NVIDIA/TensorRT-LLM/pull/23635) | merged | [TRTLLM-18344][test] Add Muse Spark Open two-node stress coverage | `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` |

## Per-PR Diff Audit Cards

### PR #19727 - [TRTLLM-16621][feat] Support DeepSeek-V4.1-Flash

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19727
- Status/date: merged / 2026-10-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseek_v41_processor.py`, `tensorrt_llm/_torch/models/deepseek_v41_vision.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` and 27 files; associated commits `16df7eaf251a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 262 files, +54974/-1547, 43948 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` added +2568/-0 (2568 lines); `tensorrt_llm/_torch/configs/deepseek_v41.py` added +1314/-0 (1314 lines); hunks: -0,0 +1,1314; symbols: DeepseekV41LayerDescriptor, to_dump_dict, build_layer_descriptors, DeepseekV41QuantRole, touching `DeepseekV41LayerDescriptor, to_dump_dict, build_layer_descriptors`; `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` added +638/-0 (638 lines); hunks: -0,0 +1,638; symbols: _to_json, _reject_image_content, _message_content_to_text, _split_tool_name, touching `_to_json, _reject_image_content, _message_content_to_text`; `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` added +576/-0 (576 lines); hunks: -0,0 +1,576; symbols: _DummyTokenizer, encode, test_thinking_mode_emits_the_numeric_reasoning_effort_preamble_by_default, test_chat_mode_emits_no_reasoning_effort_preamble, touching `_DummyTokenizer, encode, test_thinking_mode_emits_the_numeric_reasoning_effort_preamble_by_default`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` added +2568/-0 (2568 lines)
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` added +1314/-0 (1314 lines); hunks: -0,0 +1,1314; symbols: DeepseekV41LayerDescriptor, to_dump_dict, build_layer_descriptors, DeepseekV41QuantRole
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` added +638/-0 (638 lines); hunks: -0,0 +1,638; symbols: _to_json, _reject_image_content, _message_content_to_text, _split_tool_name
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` added +576/-0 (576 lines); hunks: -0,0 +1,576; symbols: _DummyTokenizer, encode, test_thinking_mode_emits_the_numeric_reasoning_effort_preamble_by_default, test_chat_mode_emits_no_reasoning_effort_preamble
  - `tensorrt_llm/_torch/models/deepseek_v41_processor.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: _num_image_tokens, _plan_image_grid, _image_token_types, DeepseekV41InputProcessor
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` added +2568/-0; `tensorrt_llm/_torch/configs/deepseek_v41.py` added +1314/-0; `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` added +638/-0; `tensorrt_llm/_torch/models/deepseek_v41_processor.py` added +387/-0; `tensorrt_llm/_torch/models/modeling_dspark_v41.py` added +318/-0
  - tests: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` added +576/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` added +302/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py` added +282/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20071 - [TRTLLM-14620][feat] Integrate calibrated DSpark confidence scoring

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20071
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; associated commits `f9637256af35`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +1017/-129, 1602 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +1/-0 (1 lines); hunks: -298,6 +298,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: load_weights, touching `load_weights`; `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +6/-5 (11 lines); hunks: -136,7 +136,7 @@ def test_v41_remap_rejects_orphan_draft_scale():; -154,16 +154,17 @@ def test_dspark_confidence_and_lm_head_use_variant_correct...; symbols: test_v41_remap_rejects_orphan_draft_scale, test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states, test_dspark_confidence_uses_prenorm_and_lm_head_uses_normalized_hidden_states, _draft_routing, touching `test_v41_remap_rejects_orphan_draft_scale, test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states, test_dspark_confidence_uses_prenorm_and_lm_head_uses_normalized_hidden_states`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +1/-0 (1 lines); hunks: -298,6 +298,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: load_weights
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +6/-5 (11 lines); hunks: -136,7 +136,7 @@ def test_v41_remap_rejects_orphan_draft_scale():; -154,16 +154,17 @@ def test_dspark_confidence_and_lm_head_use_variant_correct...; symbols: test_v41_remap_rejects_orphan_draft_scale, test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states, test_dspark_confidence_uses_prenorm_and_lm_head_uses_normalized_hidden_states, _draft_routing
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -298,6 +298,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], weight_mapper=None, **k
+        self._prepare_confidence_head_for_load(remapped)
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -136,7 +136,7 @@ def test_v41_remap_rejects_orphan_draft_scale():
-def test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states(v41):
+def test_dspark_confidence_uses_prenorm_and_lm_head_uses_normalized_hidden_states(v41):
@@ -154,16 +154,17 @@ def test_dspark_confidence_and_lm_head_use_variant_correct_hidden_states(v41):
-    _, num_proposed, logits = model.forward_head(
+    draft_tokens, confidence_scores, logits = model.forward_head(
-        confidence_threshold=0.5,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +1/-0
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +6/-5
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20134 - [TRTLLM-15766][refactor] Decouple decoder tests from private methods and split DecoderRunner by phase

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20134
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; associated commits `a3766d68f98c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 49 files, +8057/-6615, 7408 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +5/-3 (8 lines); hunks: -2135,21 +2135,23 @@ def test_adp_replay_counts_follow_final_execution(monkey...; symbols: test_adp_replay_counts_follow_final_execution, touching `test_adp_replay_counts_follow_final_execution`; `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +2/-2 (4 lines); hunks: -1063,7 +1063,7 @@ def prepare_multimodal_inputs(; -1748,7 +1748,7 @@ def _dispatch_cross_iter_prefetch(; symbols: prepare_multimodal_inputs, _dispatch_cross_iter_prefetch, touching `prepare_multimodal_inputs, _dispatch_cross_iter_prefetch`; `tensorrt_llm/_torch/models/modeling_multimodal_utils.py` modified +1/-1 (2 lines); hunks: -579,7 +579,7 @@ def fuse_input_embeds(; symbols: fuse_input_embeds, touching `fuse_input_embeds`; `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +1/-1 (2 lines); hunks: -160,7 +160,7 @@ def setup_mm_encoder_attn_metadata(; symbols: setup_mm_encoder_attn_metadata, touching `setup_mm_encoder_attn_metadata`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +5/-3 (8 lines); hunks: -2135,21 +2135,23 @@ def test_adp_replay_counts_follow_final_execution(monkey...; symbols: test_adp_replay_counts_follow_final_execution
  - `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +2/-2 (4 lines); hunks: -1063,7 +1063,7 @@ def prepare_multimodal_inputs(; -1748,7 +1748,7 @@ def _dispatch_cross_iter_prefetch(; symbols: prepare_multimodal_inputs, _dispatch_cross_iter_prefetch
  - `tensorrt_llm/_torch/models/modeling_multimodal_utils.py` modified +1/-1 (2 lines); hunks: -579,7 +579,7 @@ def fuse_input_embeds(; symbols: fuse_input_embeds
  - `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +1/-1 (2 lines); hunks: -160,7 +160,7 @@ def setup_mm_encoder_attn_metadata(; symbols: setup_mm_encoder_attn_metadata
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py` modified +350/-4748 (5098 lines)
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -2135,21 +2135,23 @@ def test_adp_replay_counts_follow_final_execution(monkeypatch, mode, speculative
-        from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
+        from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
+            DecoderInputPreparer,
+        )
-        engine = SimpleNamespace(
+        inputs = SimpleNamespace(
diff -- tensorrt_llm/_torch/models/modeling_multimodal_mixin.py
@@ -1063,7 +1063,7 @@ def prepare_multimodal_inputs(
-            # executor (see DecoderRunner._prepare_inputs) and must reach
+            # executor (see DecoderInputPreparer.prepare_inputs) and must reach
@@ -1748,7 +1748,7 @@ def _dispatch_cross_iter_prefetch(
-            # DecoderRunner._prepare_inputs.
+            # DecoderInputPreparer.prepare_inputs.
diff -- tensorrt_llm/_torch/models/modeling_multimodal_utils.py
@@ -579,7 +579,7 @@ def fuse_input_embeds(
-          executor (``DecoderRunner._prepare_inputs`` /
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +5/-3
  - runtime: `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +2/-2; `tensorrt_llm/_torch/models/modeling_multimodal_utils.py` modified +1/-1; `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +1/-1; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py` modified +350/-4748; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` added +2405/-0; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` added +1435/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20232 - [None][chore] Mass merge release/1.3 branch back to main

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20232
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`; associated commits `491fe185c642`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 133 files, +9583/-1065, 13874 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-33 (69 lines); hunks: -34,6 +34,7; -243,41 +244,43 @@ def _run_shared_moe(ep_size: int, attention_dp: bool) -> N...; symbols: _run_shared_moe, touching `_run_shared_moe`; `tensorrt_llm/_torch/configs/nemotron_h.py` added +294/-0 (294 lines); hunks: -0,0 +1,294; symbols: _pattern_to_block_types, _block_types_to_pattern, _is_natively_representable, name, touching `_pattern_to_block_types, _block_types_to_pattern, _is_natively_representable`; `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +51/-35 (86 lines); hunks: -21,6 +21,7; -520,44 +521,59 @@ def requests_using_cache_keys(cache_keys: set[Hashable]) -...; symbols: requests_using_cache_keys, touching `requests_using_cache_keys`; `tensorrt_llm/_torch/models/multimodal_encoder_graph.py` modified +21/-9 (30 lines); hunks: -24,7 +24,6; -39,6 +38,8; symbols: maybe_run, clear, _capture_key, _snapshot_metadata_tensor_ptrs, touching `maybe_run, clear, _capture_key`.
- Code diff details:
  - `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-33 (69 lines); hunks: -34,6 +34,7; -243,41 +244,43 @@ def _run_shared_moe(ep_size: int, attention_dp: bool) -> N...; symbols: _run_shared_moe
  - `tensorrt_llm/_torch/configs/nemotron_h.py` added +294/-0 (294 lines); hunks: -0,0 +1,294; symbols: _pattern_to_block_types, _block_types_to_pattern, _is_natively_representable, name
  - `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +51/-35 (86 lines); hunks: -21,6 +21,7; -520,44 +521,59 @@ def requests_using_cache_keys(cache_keys: set[Hashable]) -...; symbols: requests_using_cache_keys
  - `tensorrt_llm/_torch/models/multimodal_encoder_graph.py` modified +21/-9 (30 lines); hunks: -24,7 +24,6; -39,6 +38,8; symbols: maybe_run, clear, _capture_key, _snapshot_metadata_tensor_ptrs
  - `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +13/-8 (21 lines); hunks: -46,6 +46,7; -1752,14 +1753,18 @@ def _dispatch_cross_iter_prefetch(; symbols: _dispatch_cross_iter_prefetch
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py
@@ -34,6 +34,7 @@
+from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
@@ -243,41 +244,43 @@ def _run_shared_moe(ep_size: int, attention_dp: bool) -> None:
-            # Saturation hides wrong positive FC1 shards from the final output.
-            torch.testing.assert_close(
-                moe.shared_experts.gate_up_proj(x),
-                expected_local_gate_up,
diff -- tensorrt_llm/_torch/configs/nemotron_h.py
@@ -0,0 +1,294 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/pyexecutor/engine/multimodal.py
@@ -21,6 +21,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-33
  - runtime: `tensorrt_llm/_torch/configs/nemotron_h.py` added +294/-0; `tensorrt_llm/_torch/pyexecutor/engine/multimodal.py` modified +51/-35; `tensorrt_llm/_torch/models/multimodal_encoder_graph.py` modified +21/-9; `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +13/-8; `tensorrt_llm/_torch/configs/__init__.py` modified +12/-0; `tensorrt_llm/_torch/visual_gen/models/ltx2/pipeline_ltx2.py` modified +8/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20680 - [None][test] Add Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash and GLM-5.3-Flash perf-sanity cases; reset perf-sanity timeouts

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20680
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`; associated commits `e9d64fd54d5b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +514/-85, 822 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml
@@ -0,0 +1,102 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# DeepSeek-V4.1-Flash NVFP4 on one 4xGB300 tray, 8k/1k, embedded DSpark k=5.
+# Two shapes, the same ones the CI accuracy gate
+# TestDeepSeekV41::test_gsm8k_dspark[nvfp4-tp4 / nvfp4-dp4] runs: TEP4
+# (attention TP) at low concurrency and DEP4 (attention DP) at high
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` added +102/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20391 - [TRTLLM-14477][refactor] unify multimodal request data and item metadata

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20391
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`; associated commits `9ffa6f439576`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +4130/-1417, 8404 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +2/-1 (3 lines); hunks: -165,7 +165,8 @@ def test_processor_preserves_interleaved_text_and_image_payl...; symbols: test_processor_preserves_interleaved_text_and_image_payload, touching `test_processor_preserves_interleaved_text_and_image_payload`; `tensorrt_llm/inputs/multimodal.py` modified +520/-78 (598 lines); hunks: -1,16 +1,28; -24,6 +36,417; symbols: MultimodalItemPartition, select, select_multimodal_fields, MultimodalItemMetadata, touching `MultimodalItemPartition, select, select_multimodal_fields`; `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +201/-256 (457 lines); hunks: -31,18 +31,21; -87,7 +90,7 @@ class EncoderGroup:; symbols: EncoderGroup, _lengths_by_modality, _reorder_embeds_by_manifest, touching `EncoderGroup, _lengths_by_modality, _reorder_embeds_by_manifest`; `tensorrt_llm/_torch/models/modeling_gemma4mm.py` modified +96/-108 (204 lines); hunks: -23,7 +23,7; -42,13 +42,12; symbols: _padded_patches_per_frame, _gemma4_input_partitions, Gemma4InputProcessor, _audio_tokens_per_item, touching `_padded_patches_per_frame, _gemma4_input_partitions, Gemma4InputProcessor`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +2/-1 (3 lines); hunks: -165,7 +165,8 @@ def test_processor_preserves_interleaved_text_and_image_payl...; symbols: test_processor_preserves_interleaved_text_and_image_payload
  - `tensorrt_llm/inputs/multimodal.py` modified +520/-78 (598 lines); hunks: -1,16 +1,28; -24,6 +36,417; symbols: MultimodalItemPartition, select, select_multimodal_fields, MultimodalItemMetadata
  - `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +201/-256 (457 lines); hunks: -31,18 +31,21; -87,7 +90,7 @@ class EncoderGroup:; symbols: EncoderGroup, _lengths_by_modality, _reorder_embeds_by_manifest
  - `tensorrt_llm/_torch/models/modeling_gemma4mm.py` modified +96/-108 (204 lines); hunks: -23,7 +23,7; -42,13 +42,12; symbols: _padded_patches_per_frame, _gemma4_input_partitions, Gemma4InputProcessor, _audio_tokens_per_item
  - `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +134/-31 (165 lines); hunks: -30,9 +30,9; -194,11 +194,11 @@ def processor(self) -> AutoProcessor:; symbols: processor, dtype, get_mm_encoder_item_metadata, _build_mm_item_metadata
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py
@@ -165,7 +165,8 @@ def test_processor_preserves_interleaved_text_and_image_payload() -> None:
-    assert image["num_tokens"] == data["multimodal_embedding_lengths"] == [4, 10]
+    assert image["num_tokens"] == [4, 10]
+    assert data["multimodal_encoder_item_metadata"].output_embedding_lengths == (4, 10)
diff -- tensorrt_llm/inputs/multimodal.py
@@ -1,16 +1,28 @@
-"""Multimodal utilities for handling images and other media types in TensorRT-LLM."""
+"""Common multimodal data contracts and layout operations.
+`MultimodalItemMetadata` describes request items. `MultimodalParams`
+references processed payloads and the `MultimodalRuntimeData` view for the
+current forward. `MultimodalInput` carries the executor boundary representation.
+`MultimodalItemPartition` describes item axes and packed ranges within payloads.
diff -- tensorrt_llm/_torch/models/modeling_multimodal_mixin.py
@@ -31,18 +31,21 @@
-    Union,
-from tensorrt_llm.inputs.multimodal import MultimodalInput, MultimodalParams, MultimodalRuntimeData
-from tensorrt_llm.inputs.registry import (
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +2/-1
  - runtime: `tensorrt_llm/inputs/multimodal.py` modified +520/-78; `tensorrt_llm/_torch/models/modeling_multimodal_mixin.py` modified +201/-256; `tensorrt_llm/_torch/models/modeling_gemma4mm.py` modified +96/-108; `tensorrt_llm/_torch/models/modeling_qwen2vl.py` modified +134/-31; `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +57/-10; `tensorrt_llm/_torch/models/modeling_qwen3vl.py` modified +32/-15
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21051 - [None][fix] DeepSeek renderers: tools join the leading system message; V4.1 renders developer as system

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21051
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`; associated commits `32d8adad8625`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +165/-6, 226 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: _DummyTokenizer, test_tools_argument_joins_the_leading_system_message, test_tools_argument_follows_the_system_prompt, test_tools_argument_without_a_system_message_gets_one, touching `_DummyTokenizer, test_tools_argument_joins_the_leading_system_message, test_tools_argument_follows_the_system_prompt`; `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +49/-0 (49 lines); hunks: -335,6 +335,35 @@ def test_tools_argument_is_folded_into_a_leading_system_mes...; -464,6 +493,26 @@ def _load_vendor_encoding():; symbols: test_tools_argument_is_folded_into_a_leading_system_message, test_tools_argument_joins_the_leading_system_message, test_developer_message_renders_as_a_system_message, render, touching `test_tools_argument_is_folded_into_a_leading_system_message, test_tools_argument_joins_the_leading_system_message, test_developer_message_renders_as_a_system_message`; `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +24/-0 (24 lines); hunks: -484,3 +484,27 @@ async def pending_image_load():; symbols: pending_image_load, test_deepseek_v4_tools_argument_joins_the_leading_system_message, touching `pending_image_load, test_deepseek_v4_tools_argument_joins_the_leading_system_message`; `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-3 (17 lines); hunks: -43,7 +43,8; -616,9 +617,19 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template, touching `apply_chat_template`.
- Code diff details:
  - `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: _DummyTokenizer, test_tools_argument_joins_the_leading_system_message, test_tools_argument_follows_the_system_prompt, test_tools_argument_without_a_system_message_gets_one
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +49/-0 (49 lines); hunks: -335,6 +335,35 @@ def test_tools_argument_is_folded_into_a_leading_system_mes...; -464,6 +493,26 @@ def _load_vendor_encoding():; symbols: test_tools_argument_is_folded_into_a_leading_system_message, test_tools_argument_joins_the_leading_system_message, test_developer_message_renders_as_a_system_message, render
  - `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +24/-0 (24 lines); hunks: -484,3 +484,27 @@ async def pending_image_load():; symbols: pending_image_load, test_deepseek_v4_tools_argument_joins_the_leading_system_message
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-3 (17 lines); hunks: -43,7 +43,8; -616,9 +617,19 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template
  - `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` modified +7/-2 (9 lines); hunks: -53,8 +53,13 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py` added +62/-0; `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +49/-0; `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py` modified +24/-0
  - runtime: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-3; `tensorrt_llm/tokenizer/deepseek_v32/tokenizer.py` modified +7/-2; `tensorrt_llm/tokenizer/deepseek_v4/tokenizer.py` modified +7/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/llmapi/test_deepseek_v32_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v4_tokenizer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21080 - [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21080
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`; associated commits `1c661a0927b1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1315/-15, 1477 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +6/-1 (7 lines); hunks: -10,7 +10,9; -49,6 +51,7 @@ server_configs:.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +6/-1 (7 lines); hunks: -10,7 +10,9; -49,6 +51,7 @@ server_configs:
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +6/-1
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21053 - [None][fix] Responses: a reasoning object turns thinking on; DeepSeek-V4.1 takes OpenAI effort levels

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21053
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`; associated commits `0c259e600387`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +77/-4, 119 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-1 (15 lines); hunks: -89,6 +89,16; -612,8 +622,11 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template, touching `apply_chat_template`; `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +15/-0 (15 lines); hunks: -311,6 +311,21 @@ def test_apply_chat_template_passes_through_reasoning_effor...; symbols: test_apply_chat_template_passes_through_reasoning_effort, test_apply_chat_template_places_openai_effort_levels_on_the_budget, test_apply_chat_template_tokenizes_the_rendered_prompt, touching `test_apply_chat_template_passes_through_reasoning_effort, test_apply_chat_template_places_openai_effort_levels_on_the_budget, test_apply_chat_template_tokenizes_the_rendered_prompt`.
- Code diff details:
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-1 (15 lines); hunks: -89,6 +89,16; -612,8 +622,11 @@ def apply_chat_template(self, messages, tools=None, **kwargs):; symbols: apply_chat_template
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +15/-0 (15 lines); hunks: -311,6 +311,21 @@ def test_apply_chat_template_passes_through_reasoning_effor...; symbols: test_apply_chat_template_passes_through_reasoning_effort, test_apply_chat_template_places_openai_effort_levels_on_the_budget, test_apply_chat_template_tokenizes_the_rendered_prompt
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +14/-1
  - tests: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +15/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21088 - [None][feat] Support layer and buffer reuse policies for attention and SSM

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21088
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`; associated commits `f58c2fecb9ea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +1508/-380, 3285 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +7/-7 (14 lines); hunks: -17,7 +17,7; -72,18 +72,18 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery, touching `test_snapshot_policy_follows_reuse_and_encoder_recovery`; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +137/-86 (223 lines); hunks: -236,8 +236,8 @@ void KvCache::_collectReuseCandidates(); -259,8 +259,7 @@ void KvCache::_collectReuseCandidates(); `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp` modified +29/-71 (100 lines); hunks: -69,6 +69,11 @@ std::map StorageConfig::bufferAttributes() const; -77,7 +82,8 @@ std::map StorageConfig::bufferAttributes() const; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/lifeCycleRegistry.h` modified +49/-34 (83 lines); hunks: -40,22 +40,7 @@ struct AttnLifeCycle; -89,7 +74,7 @@ struct AttnLifeCycle; symbols: LifeCycleRegistry, touching `LifeCycleRegistry`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +7/-7 (14 lines); hunks: -17,7 +17,7; -72,18 +72,18 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery
  - `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +137/-86 (223 lines); hunks: -236,8 +236,8 @@ void KvCache::_collectReuseCandidates(); -259,8 +259,7 @@ void KvCache::_collectReuseCandidates()
  - `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp` modified +29/-71 (100 lines); hunks: -69,6 +69,11 @@ std::map StorageConfig::bufferAttributes() const; -77,7 +82,8 @@ std::map StorageConfig::bufferAttributes() const
  - `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/lifeCycleRegistry.h` modified +49/-34 (83 lines); hunks: -40,22 +40,7 @@ struct AttnLifeCycle; -89,7 +74,7 @@ struct AttnLifeCycle; symbols: LifeCycleRegistry
  - `cpp/tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2.cpp` modified +38/-25 (63 lines); hunks: -1492,18 +1492,18 @@ void KvCacheManagerV2Bindings::initBindings(nb::module_& m); -1512,7 +1512,8 @@ void KvCacheManagerV2Bindings::initBindings(nb::module_& m)
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py
@@ -17,7 +17,7 @@
-from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionReusePolicy, _introspection
+from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy, _introspection
@@ -72,18 +72,18 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(
-            AttentionReusePolicy.PRIVATE
+            ReusePolicy.PRIVATE
-            else AttentionReusePolicy.OPTIONAL
diff -- cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp
@@ -236,8 +236,8 @@ void KvCache::_collectReuseCandidates()
-        auto const policy = attention ? attention->reusePolicy : AttentionReusePolicy::REQUIRED;
-        ReuseGroupStatus status{lc, policy, end, end > 0 && policy == AttentionReusePolicy::REQUIRED, {}};
+        auto const policy = reusePolicy(lifeCycles[lc]);
+        ReuseGroupStatus status{lc, policy, end, end > 0 && policy == ReusePolicy::REQUIRED, {}};
@@ -259,8 +259,7 @@ void KvCache::_collectReuseCandidates()
-        if (attention && attention->allowsCheckpoint() && end > 0 && end % mTokensPerBlock == 0
diff -- cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp
@@ -69,6 +69,11 @@ std::map<BufferId, BufferAttr> StorageConfig::bufferAttributes() const
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +7/-7
  - runtime: `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +137/-86; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp` modified +29/-71; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/lifeCycleRegistry.h` modified +49/-34; `cpp/tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2.cpp` modified +38/-25; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.cpp` modified +46/-9; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storageManager.cpp` modified +27/-23
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21104 - [None][fix] DeepSeek-V4.1: namespaced Responses tools and calls in the checkpoint's form

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21104
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/serve/extensions/deepseek_v41.py`, `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py`, `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`; associated commits `a8ec29c58e19`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +745/-28, 900 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +119/-0 (119 lines); hunks: -226,6 +226,104 @@ def test_tool_names_are_namespace_qualified():; -426,6 +524,21 @@ def _load_vendor_encoding():; symbols: test_tool_names_are_namespace_qualified, _assistant_call, test_tool_call_names_are_namespace_qualified, test_a_call_name_the_encoder_rejects_is_rendered_as_written, touching `test_tool_names_are_namespace_qualified, _assistant_call, test_tool_call_names_are_namespace_qualified`; `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +87/-8 (95 lines); hunks: -40,8 +40,9; -207,12 +208,89 @@ def _tools_from_openai_format(tools: list[dict[str, Any]])...; symbols: _tools_from_openai_format, _tool_calls_from_openai_format, _tool_call_name_for_encoding, _qualified_names_by_dotted_spelling, touching `_tools_from_openai_format, _tool_calls_from_openai_format, _tool_call_name_for_encoding`; `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` added +323/-0 (323 lines); hunks: -0,0 +1,323; symbols: _object, _responses_tools, _checkpoint_tools, _request, touching `_object, _responses_tools, _checkpoint_tools`; `tensorrt_llm/serve/extensions/deepseek_v41.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: DeepseekV41ServingExtension, serialize_tool, touching `DeepseekV41ServingExtension, serialize_tool`.
- Code diff details:
  - `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +119/-0 (119 lines); hunks: -226,6 +226,104 @@ def test_tool_names_are_namespace_qualified():; -426,6 +524,21 @@ def _load_vendor_encoding():; symbols: test_tool_names_are_namespace_qualified, _assistant_call, test_tool_call_names_are_namespace_qualified, test_a_call_name_the_encoder_rejects_is_rendered_as_written
  - `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +87/-8 (95 lines); hunks: -40,8 +40,9; -207,12 +208,89 @@ def _tools_from_openai_format(tools: list[dict[str, Any]])...; symbols: _tools_from_openai_format, _tool_calls_from_openai_format, _tool_call_name_for_encoding, _qualified_names_by_dotted_spelling
  - `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` added +323/-0 (323 lines); hunks: -0,0 +1,323; symbols: _object, _responses_tools, _checkpoint_tools, _request
  - `tensorrt_llm/serve/extensions/deepseek_v41.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: DeepseekV41ServingExtension, serialize_tool
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py` modified +119/-0; `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py` added +323/-0
  - runtime: `tensorrt_llm/tokenizer/deepseek_v41/tokenizer.py` modified +87/-8; `tensorrt_llm/serve/extensions/deepseek_v41.py` added +57/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/llmapi/test_deepseek_v41_tokenizer.py`, `tests/unittest/llmapi/apps/test_responses_deepseek_v41_namespaces.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20769 - [None][fix] Run DeepSeek-V4.1-Flash on SM120

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20769
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; associated commits `c94fc1c5ada2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +140/-31, 411 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +2/-0 (2 lines); hunks: -2317,6 +2317,8 @@ def test_empty_decoder_layer_participates_only_in_required...; symbols: test_empty_decoder_layer_participates_only_in_required_collectives, test_empty_decoder_moe_runs_expert_communication_without_local_gemms, touching `test_empty_decoder_layer_participates_only_in_required_collectives, test_empty_decoder_moe_runs_expert_communication_without_local_gemms`; `tensorrt_llm/_torch/modules/linear.py` modified +35/-7 (42 lines); hunks: -3462,15 +3462,42 @@ def apply(self, module: Linear, input: torch.Tensor,; -3532,8 +3559,9 @@ class MXFP8LinearMethod(LinearMethodBase):; symbols: apply, _mxfp8_cutlass_op_available, _mxfp8_flashinfer_only, mxfp8_gemm_backend_override, touching `apply, _mxfp8_cutlass_op_available, _mxfp8_flashinfer_only`; `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +19/-5 (24 lines); hunks: -13,7 +13,11; -108,15 +112,21 @@ def __init__(; symbols: __init__, _project_output, forward, touching `__init__, _project_output, forward`; `tensorrt_llm/_torch/attention/backends/sparse/csa2/weights.py` modified +17/-0 (17 lines); hunks: -5,6 +5,9; -188,5 +191,19 @@ def load_attention_weights(; symbols: load_attention_weights, touching `load_attention_weights`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +2/-0 (2 lines); hunks: -2317,6 +2317,8 @@ def test_empty_decoder_layer_participates_only_in_required...; symbols: test_empty_decoder_layer_participates_only_in_required_collectives, test_empty_decoder_moe_runs_expert_communication_without_local_gemms
  - `tensorrt_llm/_torch/modules/linear.py` modified +35/-7 (42 lines); hunks: -3462,15 +3462,42 @@ def apply(self, module: Linear, input: torch.Tensor,; -3532,8 +3559,9 @@ class MXFP8LinearMethod(LinearMethodBase):; symbols: apply, _mxfp8_cutlass_op_available, _mxfp8_flashinfer_only, mxfp8_gemm_backend_override
  - `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +19/-5 (24 lines); hunks: -13,7 +13,11; -108,15 +112,21 @@ def __init__(; symbols: __init__, _project_output, forward
  - `tensorrt_llm/_torch/attention/backends/sparse/csa2/weights.py` modified +17/-0 (17 lines); hunks: -5,6 +5,9; -188,5 +191,19 @@ def load_attention_weights(; symbols: load_attention_weights
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` modified +7/-3 (10 lines); hunks: -961,7 +961,11 @@ def _run_autotuner_warmup(; -985,15 +989,15 @@ def _run_autotuner_warmup(; symbols: _run_autotuner_warmup
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +2/-0
  - runtime: `tensorrt_llm/_torch/modules/linear.py` modified +35/-7; `tensorrt_llm/_torch/attention/backends/sparse/csa2/module.py` modified +19/-5; `tensorrt_llm/_torch/attention/backends/sparse/csa2/weights.py` modified +17/-0; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/warmup.py` modified +7/-3; `cpp/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/sm120_blockwise_gemm/sm120_fp8_gemm_1d1d.cuh` modified +7/-1; `tensorrt_llm/_torch/attention/backends/sparse/csa2/backend.py` modified +4/-4
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20078 - [TRTLLM-14620][feat] Enable opt-in DSpark decode confidence scheduling

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20078
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_dspark_v41.py`; associated commits `63ef35ea7ebb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +3845/-1963, 6826 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +0/-3 (3 lines); hunks: -295,9 +295,6 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +0/-3 (3 lines); hunks: -295,9 +295,6 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: load_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -295,9 +295,6 @@ def load_weights(self, weights: dict[str, torch.Tensor], weight_mapper=None, **k
-        confidence_prefix = f"mtp_layers.{self.num_stages - 1}.confidence_head."
-        if not any(name.startswith(confidence_prefix) for name in remapped):
-            last.confidence_head = None
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_dspark_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21063 - [None][test] Add coverage for DeepseekV41ForConditionalGeneration

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21063
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py`; associated commits `19c1f46acc73`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +168/-0, 176 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: test_conditional_generation_image_forward, touching `test_conditional_generation_image_forward`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: test_conditional_generation_image_forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py` added +167/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_deepseekv41_multimodal.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21067 - [None][feat] Rubin merge back: MLA, DSpark, DWDP, Helix

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21067
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; associated commits `87e8679bb103`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +6081/-1900, 10515 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +2/-2 (4 lines); hunks: -360,7 +360,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(m...; -421,7 +421,7 @@ def capture_attention(q, *args):; symbols: test_v41_stage_collapses_with_previous_not_current_mix, capture_attention, touching `test_v41_stage_collapses_with_previous_not_current_mix, capture_attention`; `tensorrt_llm/_torch/models/modeling_dspark.py` modified +634/-95 (729 lines); hunks: -83,7 +83,7 @@ class or the edge would become a cycle.; -99,7 +99,7 @@ class or the edge would become a cycle.; symbols: or, _rope_last_dims, touching `or, _rope_last_dims`; `tensorrt_llm/_torch/models/modeling_dflash.py` modified +113/-52 (165 lines); hunks: -24,10 +24,12; -157,7 +159,7 @@ def dflash_trtllm_windowed_block_attention(; symbols: dflash_trtllm_windowed_block_attention, dflash_trtllm_folded_block_attention, declares_lilicorr, __init__, touching `dflash_trtllm_windowed_block_attention, dflash_trtllm_folded_block_attention, declares_lilicorr`; `tensorrt_llm/_torch/models/modeling_speculative.py` modified +1/-0 (1 lines); hunks: -1599,6 +1599,7 @@ def external_drafter_config_kwargs(model_config, spec_conf...; symbols: external_drafter_config_kwargs, touching `external_drafter_config_kwargs`.
- Code diff details:
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +2/-2 (4 lines); hunks: -360,7 +360,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(m...; -421,7 +421,7 @@ def capture_attention(q, *args):; symbols: test_v41_stage_collapses_with_previous_not_current_mix, capture_attention
  - `tensorrt_llm/_torch/models/modeling_dspark.py` modified +634/-95 (729 lines); hunks: -83,7 +83,7 @@ class or the edge would become a cycle.; -99,7 +99,7 @@ class or the edge would become a cycle.; symbols: or, _rope_last_dims
  - `tensorrt_llm/_torch/models/modeling_dflash.py` modified +113/-52 (165 lines); hunks: -24,10 +24,12; -157,7 +159,7 @@ def dflash_trtllm_windowed_block_attention(; symbols: dflash_trtllm_windowed_block_attention, dflash_trtllm_folded_block_attention, declares_lilicorr, __init__
  - `tensorrt_llm/_torch/models/modeling_speculative.py` modified +1/-0 (1 lines); hunks: -1599,6 +1599,7 @@ def external_drafter_config_kwargs(model_config, spec_conf...; symbols: external_drafter_config_kwargs
  - `tensorrt_llm/_torch/attention/backends/fp4_mla/fp4_mla_cutedsl_mufu16.py` modified +947/-688 (1635 lines); hunks: -377,13 +377,19 @@ def _initial_float_from_argv(option: str, default: float)...; -408,7 +414,6 @@ def _initial_float_from_argv(option: str, default: float) ->...; symbols: _initial_float_from_argv, KvCache3DLayout
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -360,7 +360,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(monkeypatch):
-        modeling_dspark, "dspark_attention_forward", Mock(return_value=attention_output)
+        modeling_dspark, "_dspark_attention_forward_legacy", Mock(return_value=attention_output)
@@ -421,7 +421,7 @@ def capture_attention(q, *args):
-        modeling_dspark.dspark_attention_forward(x, main_x, 1, window, **kwargs)
+        modeling_dspark._dspark_attention_forward_legacy(x, main_x, 1, window, **kwargs)
diff -- tensorrt_llm/_torch/models/modeling_dspark.py
@@ -83,7 +83,7 @@ class or the edge would become a cycle.
-from typing import Any, Dict, List, NamedTuple, Optional
+from typing import Any, Callable, Dict, List, NamedTuple, Optional
@@ -99,7 +99,7 @@ class or the edge would become a cycle.
-from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
+from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE, IS_CUTLASS_DSL_RUBIN_AVAILABLE
@@ -112,7 +112,7 @@ class or the edge would become a cycle.
diff -- tensorrt_llm/_torch/models/modeling_dflash.py
@@ -24,10 +24,12 @@
-    DFLASH_CONTEXT_LOWERING,
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +2/-2
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark.py` modified +634/-95; `tensorrt_llm/_torch/models/modeling_dflash.py` modified +113/-52; `tensorrt_llm/_torch/models/modeling_speculative.py` modified +1/-0; `tensorrt_llm/_torch/attention/backends/fp4_mla/fp4_mla_cutedsl_mufu16.py` modified +947/-688; `tensorrt_llm/_torch/custom_ops/dspark_attention_custom_op.py` modified +404/-232; `tensorrt_llm/_torch/attention/kernels/blackwell/dspark/attention_kernel.py` modified +466/-137
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21976 - [None][chore] Follow-ups for #21067 review comments

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21976
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; associated commits `8fc326f32f31`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +503/-1361, 2988 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +3/-2 (5 lines); hunks: -144,6 +144,8 @@ class DSv41DSparkDraftModel(DSv4DSparkDraftModel):; -303,8 +305,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: DSv41DSparkDraftModel, load_weights, touching `DSv41DSparkDraftModel, load_weights`; `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +12/-2 (14 lines); hunks: -253,6 +253,16 @@ def test_v41_block32_dequant_uses_each_tile_scale():; -360,7 +370,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(m...; symbols: test_v41_block32_dequant_uses_each_tile_scale, test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_uses_smaller_expert_bank_without_changing_target, test_v41_stage_collapses_with_previous_not_current_mix, touching `test_v41_block32_dequant_uses_each_tile_scale, test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_uses_smaller_expert_bank_without_changing_target`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +3/-2 (5 lines); hunks: -144,6 +144,8 @@ class DSv41DSparkDraftModel(DSv4DSparkDraftModel):; -303,8 +305,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], wei...; symbols: DSv41DSparkDraftModel, load_weights
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +12/-2 (14 lines); hunks: -253,6 +253,16 @@ def test_v41_block32_dequant_uses_each_tile_scale():; -360,7 +370,7 @@ def test_v41_stage_collapses_with_previous_not_current_mix(m...; symbols: test_v41_block32_dequant_uses_each_tile_scale, test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_uses_smaller_expert_bank_without_changing_target, test_v41_stage_collapses_with_previous_not_current_mix
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -144,6 +144,8 @@ class DSv41DSparkDraftModel(DSv4DSparkDraftModel):
+    # V4.1 binds BF16 attention projections; the FP8 backend is rejected.
+    supports_fp8_attn_projections = False
@@ -303,8 +305,7 @@ def load_weights(self, weights: dict[str, torch.Tensor], weight_mapper=None, **k
-        self.dspark_model.post_load_weights()
-        self.dspark_model.cache_attn_weights_from_state_dict(weights)
+        self.dspark_model.post_load_weights(weights)
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -253,6 +253,16 @@ def test_v41_block32_dequant_uses_each_tile_scale():
+def test_v41_draft_rejects_fp8_attention_projections(monkeypatch: pytest.MonkeyPatch) -> None:
+    monkeypatch.setenv("TRTLLM_DSPARK_LINEAR_BACKEND", "fp8")
+    assert DSv41DSparkDraftModel.supports_fp8_attn_projections is False
+    mapping = SimpleNamespace(tp_size=1, enable_attention_dp=False)
+    with pytest.raises(ValueError, match="not supported by this DSpark drafter"):
+        modeling_dspark._use_dspark_bf16_linear(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +3/-2
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +12/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22006 - [None][infra] Extend advisory Pyrefly coverage to tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22006
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`; associated commits `18fa527c1e20`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 160 files, +1102/-788, 3992 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py` modified +1/-0 (1 lines); hunks: -242,6 +242,7 @@ def test_engram_image_boundaries_survive_request_lifecycle(m...; symbols: test_engram_image_boundaries_survive_request_lifecycle, touching `test_engram_image_boundaries_survive_request_lifecycle`; `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-0 (2 lines); hunks: -41,6 +41,7 @@ def independent_window_reference(model, metadata, ids, window=...; -424,6 +425,7 @@ def configure_deferral(ced_enabled):; symbols: independent_window_reference, configure_deferral, touching `independent_window_reference, configure_deferral`; `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +1/-0 (1 lines); hunks: -231,6 +231,7 @@ def admit(request_id):; symbols: admit, touching `admit`; `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +1/-0 (1 lines); hunks: -304,6 +304,7 @@ def fail_resize(self, req, num_tokens):; symbols: fail_resize, touching `fail_resize`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py` modified +1/-0 (1 lines); hunks: -242,6 +242,7 @@ def test_engram_image_boundaries_survive_request_lifecycle(m...; symbols: test_engram_image_boundaries_survive_request_lifecycle
  - `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-0 (2 lines); hunks: -41,6 +41,7 @@ def independent_window_reference(model, metadata, ids, window=...; -424,6 +425,7 @@ def configure_deferral(ced_enabled):; symbols: independent_window_reference, configure_deferral
  - `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +1/-0 (1 lines); hunks: -231,6 +231,7 @@ def admit(request_id):; symbols: admit
  - `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +1/-0 (1 lines); hunks: -304,6 +304,7 @@ def fail_resize(self, req, num_tokens):; symbols: fail_resize
  - `tensorrt_llm/executor/ray/gpu_worker.py` modified +7/-1 (8 lines); hunks: -18,7 +18,7; -42,6 +42,12
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py
@@ -242,6 +242,7 @@ def test_engram_image_boundaries_survive_request_lifecycle(monkeypatch: pytest.M
+    addresses = None
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_ced.py
@@ -41,6 +41,7 @@ def independent_window_reference(model, metadata, ids, window=128, chunks=None):
+    state = None
@@ -424,6 +425,7 @@ def configure_deferral(ced_enabled):
+                out = None
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py
@@ -231,6 +231,7 @@ def admit(request_id):
+                output = None
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py
@@ -304,6 +304,7 @@ def fail_resize(self, req, num_tokens):
+        output = None
diff -- tensorrt_llm/executor/ray/gpu_worker.py
@@ -18,7 +18,7 @@
-from typing import Any, List, Optional, Type
+from typing import TYPE_CHECKING, Any, List, Optional, Type
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py` modified +1/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +1/-0; `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +1/-0
  - runtime: `tensorrt_llm/executor/ray/gpu_worker.py` modified +7/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal_backbone.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21438 - [TRTLLM-16622][feat] DeepSeek-V4.1: Perf optimizations for DS-V4.1-Flash-NVFP4

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21438
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseek_v41_processor.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` and 19 files; associated commits `bb8356191651`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 419 files, +61116/-5851, 73313 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1298/-106 (1404 lines); hunks: -15,14 +15,18; -44,20 +48,37; symbols: __init__, forward, attend_live_rows, _forward_live_rows, touching `__init__, forward, attend_live_rows`; `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` added +427/-0 (427 lines); hunks: -0,0 +1,427; symbols: PassRows, clear, live_counts, decoder_pass_buckets, touching `PassRows, clear, live_counts`; `tensorrt_llm/_torch/models/deepseek_v41_processor.py` modified +121/-2 (123 lines); hunks: -14,8 +14,10; -29,15 +31,101; symbols: _TurnPrefixTokenCache, __init__, supports, encode, touching `_TurnPrefixTokenCache, __init__, supports`; `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +107/-0 (107 lines); hunks: -2,6 +2,8; -25,6 +27,7; symbols: test_wrapper_request_lifecycle_preserves_image_history, _shared_cache_frontend, test_prompt_token_cache_shared_by_processes, touching `test_wrapper_request_lifecycle_preserves_image_history, _shared_cache_frontend, test_prompt_token_cache_shared_by_processes`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1298/-106 (1404 lines); hunks: -15,14 +15,18; -44,20 +48,37; symbols: __init__, forward, attend_live_rows, _forward_live_rows
  - `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` added +427/-0 (427 lines); hunks: -0,0 +1,427; symbols: PassRows, clear, live_counts, decoder_pass_buckets
  - `tensorrt_llm/_torch/models/deepseek_v41_processor.py` modified +121/-2 (123 lines); hunks: -14,8 +14,10; -29,15 +31,101; symbols: _TurnPrefixTokenCache, __init__, supports, encode
  - `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +107/-0 (107 lines); hunks: -2,6 +2,8; -25,6 +27,7; symbols: test_wrapper_request_lifecycle_preserves_image_history, _shared_cache_frontend, test_prompt_token_cache_shared_by_processes
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +54/-10 (64 lines); hunks: -470,25 +470,69 @@ def parse_quantization_layout(; symbols: parse_quantization_layout, encoder_replay_enabled, bounded_replay_tokens, decoder_bounded_replay_enabled
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -15,14 +15,18 @@
+import json
+from collections.abc import Callable
+from pathlib import Path
+from tensorrt_llm._utils import mpi_disabled
@@ -44,20 +48,37 @@
+    bounded_replay_tokens,
diff -- tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py
@@ -0,0 +1,427 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Breakable CUDA graphs for the two passes of attention-DP bounded-replay prefill.
+The model builds them only with breakable prefill CUDA graphs
+(``prefill_cuda_graph_backend=breakable``). Every attention-DP prefill batch then carries a
+decoder replay plan, so no prefill replays a whole-body graph: prefill forwards run their
diff -- tensorrt_llm/_torch/models/deepseek_v41_processor.py
@@ -14,8 +14,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1298/-106; `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` added +427/-0; `tensorrt_llm/_torch/models/deepseek_v41_processor.py` modified +121/-2; `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +54/-10; `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +4/-0; `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +0/-0
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +107/-0; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +595/-26
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21778 - [TRTLLM-14954][feat] Add MoeConfig.tactic to pin a MoE implementation by its id

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21778
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; associated commits `ef83ce246944`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 67 files, +6951/-1349, 10831 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +6/-3 (9 lines); hunks: -32,7 +32,7; -316,7 +316,7 @@ def __init__(; symbols: __init__, _draft_quant_config_dict, touching `__init__, _draft_quant_config_dict`; `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +107/-3 (110 lines); hunks: -22,6 +22,8; -33,6 +35,8; symbols: test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_draft_uses_smaller_expert_bank_without_changing_target, fake_init, touching `test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_draft_uses_smaller_expert_bank_without_changing_target`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +6/-3 (9 lines); hunks: -32,7 +32,7; -316,7 +316,7 @@ def __init__(; symbols: __init__, _draft_quant_config_dict
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +107/-3 (110 lines); hunks: -22,6 +22,8; -33,6 +35,8; symbols: test_v41_draft_rejects_fp8_attention_projections, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_draft_uses_smaller_expert_bank_without_changing_target, fake_init
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -32,7 +32,7 @@
-from ..model_config import ModelConfig
+from ..model_config import ModelConfig, MoESelection
@@ -316,7 +316,7 @@ def __init__(
-        draft_moe_backend: str | None = None,
+        draft_moe_selection: MoESelection | None = None,
@@ -377,9 +377,10 @@ def __init__(
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -22,6 +22,8 @@
+from tensorrt_llm._torch import model_config as model_config_module
+from tensorrt_llm._torch.model_config import ModelConfig, MoESelection
@@ -33,6 +35,8 @@
+from tensorrt_llm.models.modeling_utils import QuantConfig
+from tensorrt_llm.quantization.mode import QuantAlgo
@@ -274,11 +278,85 @@ def test_v41_draft_rejects_fp8_attention_projections(monkeypatch: pytest.MonkeyP
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +6/-3
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +107/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20802 - [None][feat] Let users choose the attention backend for each multimodal encoder

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20802
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`; associated commits `ed33911e7de4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +1097/-14, 1633 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +3/-0 (3 lines); hunks: -41,6 +41,9 @@ class DeepseekV41ForConditionalGeneration(MultimodalModelMixin...; symbols: DeepseekV41ForConditionalGeneration, __init__, touching `DeepseekV41ForConditionalGeneration, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +3/-0 (3 lines); hunks: -41,6 +41,9 @@ class DeepseekV41ForConditionalGeneration(MultimodalModelMixin...; symbols: DeepseekV41ForConditionalGeneration, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py
@@ -41,6 +41,9 @@ class DeepseekV41ForConditionalGeneration(MultimodalModelMixin, PreTrainedModel)
+    # The vision encoder calls SDPA directly.
+    supported_encoder_attention_backends = {"vision": frozenset()}
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22022 - [None][fix] Enable draft_len_schedule for dspark

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22022
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; associated commits `12621d786e72`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +702/-41, 921 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +7/-5 (12 lines); hunks: -2171,8 +2171,8 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; -2181,12 +2181,14 @@ def test_adp_replay_counts_follow_final_execution(monkey...; symbols: test_adp_replay_counts_follow_final_execution, touching `test_adp_replay_counts_follow_final_execution`; `tensorrt_llm/_torch/speculative/dspark.py` modified +221/-33 (254 lines); hunks: -1288,7 +1288,9 @@ def _fork_backfill_projection(; -1464,6 +1466,205 @@ def _draft_gen_block_batched(; symbols: _fork_backfill_projection, _draft_gen_block_batched, _snapshot_persistent_state, _restore_persistent_state, touching `_fork_backfill_projection, _draft_gen_block_batched, _snapshot_persistent_state`; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` modified +21/-2 (23 lines); hunks: -69,7 +69,11; -106,6 +110,13 @@ def resolve_runtime_draft_len(; symbols: resolve_runtime_draft_len, dspark_schedules_draft_len, uses_full_generation_page_table, _get_all_rank_num_tokens_and_spec_counts, touching `resolve_runtime_draft_len, dspark_schedules_draft_len, uses_full_generation_page_table`; `tensorrt_llm/llmapi/llm_args.py` modified +7/-0 (7 lines); hunks: -4510,6 +4510,13 @@ def validate_confidence_scheduling(self):; symbols: validate_confidence_scheduling, touching `validate_confidence_scheduling`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +7/-5 (12 lines); hunks: -2171,8 +2171,8 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; -2181,12 +2181,14 @@ def test_adp_replay_counts_follow_final_execution(monkey...; symbols: test_adp_replay_counts_follow_final_execution
  - `tensorrt_llm/_torch/speculative/dspark.py` modified +221/-33 (254 lines); hunks: -1288,7 +1288,9 @@ def _fork_backfill_projection(; -1464,6 +1466,205 @@ def _draft_gen_block_batched(; symbols: _fork_backfill_projection, _draft_gen_block_batched, _snapshot_persistent_state, _restore_persistent_state
  - `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` modified +21/-2 (23 lines); hunks: -69,7 +69,11; -106,6 +110,13 @@ def resolve_runtime_draft_len(; symbols: resolve_runtime_draft_len, dspark_schedules_draft_len, uses_full_generation_page_table, _get_all_rank_num_tokens_and_spec_counts
  - `tensorrt_llm/llmapi/llm_args.py` modified +7/-0 (7 lines); hunks: -4510,6 +4510,13 @@ def validate_confidence_scheduling(self):; symbols: validate_confidence_scheduling
  - `tensorrt_llm/_torch/speculative/interface.py` modified +5/-1 (6 lines); hunks: -534,7 +534,8 @@ def support_capturable_guided_decoder(self):; -746,6 +747,9 @@ class SpecMetadata:; symbols: support_capturable_guided_decoder, support_dynamic_draft_len, need_load_draft_weights, SpecMetadata
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -2171,8 +2171,8 @@ def test_adp_replay_counts_follow_final_execution(monkeypatch, mode, speculative
-                    [local_rows, decoder_rows, required, 6, 1, 1],
-                    [513, peer_rows, peer_required, 9, 2, 2],
+                    [local_rows, decoder_rows, required, 6, 1, 1, 3],
+                    [513, peer_rows, peer_required, 9, 2, 2, 0],
@@ -2181,12 +2181,14 @@ def test_adp_replay_counts_follow_final_execution(monkeypatch, mode, speculative
-        spec = SimpleNamespace(dp_num_tokens=lambda: 6, seq_lens=[6], num_generations=1)
diff -- tensorrt_llm/_torch/speculative/dspark.py
@@ -1288,7 +1288,9 @@ def _fork_backfill_projection(
-            width <= 1
+            # The draft step back-fills max_draft_len rows per request, so only
+            # a full-length window projects exactly the rows it takes.
+            spec_metadata.runtime_draft_len != self.max_draft_len
@@ -1464,6 +1466,205 @@ def _draft_gen_block_batched(
+    def _snapshot_persistent_state(self) -> tuple:
diff -- tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py
@@ -69,7 +69,11 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +7/-5
  - runtime: `tensorrt_llm/_torch/speculative/dspark.py` modified +221/-33; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/inputs.py` modified +21/-2; `tensorrt_llm/llmapi/llm_args.py` modified +7/-0; `tensorrt_llm/_torch/speculative/interface.py` modified +5/-1; `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/metadata.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22414 - [TRTLLM-16622][feat] DeepSeek-V4.1: MXFP4 Engram tables

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22414
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`; associated commits `befcc89dcf1f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +296/-78, 866 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +43/-0 (43 lines); hunks: -63,6 +63,7; -374,6 +375,17 @@ def logical_shape(self, stored_shape: Sequence[int]) -> Tup...; symbols: logical_shape, parse_quantization_layout, engram_table_is_mxfp4, touching `logical_shape, parse_quantization_layout, engram_table_is_mxfp4`; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +18/-7 (25 lines); hunks: -52,6 +52,7; -434,7 +435,8 @@ def _engram_table_share_key(checkpoint_dir: Optional[str], l...; symbols: _engram_table_share_key, DeepseekV41Engram, __init__, _load_from_state_dict, touching `_engram_table_share_key, DeepseekV41Engram, __init__`; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +56/-26 (82 lines); hunks: -52,17 +52,35 @@ def _buckets(num_heads: int) -> list[int]:; -100,7 +118,7 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _buckets, _checkpoint, _table_values, _config, touching `_buckets, _checkpoint, _table_values`.
- Code diff details:
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +43/-0 (43 lines); hunks: -63,6 +63,7; -374,6 +375,17 @@ def logical_shape(self, stored_shape: Sequence[int]) -> Tup...; symbols: logical_shape, parse_quantization_layout, engram_table_is_mxfp4
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +18/-7 (25 lines); hunks: -52,6 +52,7; -434,7 +435,8 @@ def _engram_table_share_key(checkpoint_dir: Optional[str], l...; symbols: _engram_table_share_key, DeepseekV41Engram, __init__, _load_from_state_dict
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +56/-26 (82 lines); hunks: -52,17 +52,35 @@ def _buckets(num_heads: int) -> list[int]:; -100,7 +118,7 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _buckets, _checkpoint, _table_values, _config
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +43/-0; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +18/-7
  - tests: `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +56/-26
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22360 - [TRTLLM-16622][perf] DeepSeek-V4.1: mHC split boundaries and coefficient kernels for decode batches

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22360
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; associated commits `079a3fb6bc3c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +3167/-107, 3729 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +63/-21 (84 lines); hunks: -60,9 +60,12; -1010,17 +1013,38 @@ def apply(states: torch.Tensor) -> None:; symbols: apply, _mhc_split, _mhc_fused_allreduce, forward, touching `apply, _mhc_split, _mhc_fused_allreduce`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +63/-21 (84 lines); hunks: -60,9 +60,12; -1010,17 +1013,38 @@ def apply(states: torch.Tensor) -> None:; symbols: apply, _mhc_split, _mhc_fused_allreduce, forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +63/-21
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22336 - [TRTLLM-17681][test] Select MoE implementations by tactic in tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22336
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/deepseek_v41_serving.py`, `tests/integration/defs/test_deepseek_v41_ced.py`; associated commits `5e539ccff189`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 51 files, +1621/-1003, 2875 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/test_deepseek_v41_ced.py` modified +2/-1 (3 lines); hunks: -15,6 +15,7; -56,7 +57,7 @@ def ced_llm():; symbols: ced_llm, touching `ced_llm`; `tests/integration/defs/deepseek_v41_serving.py` modified +1/-1 (2 lines); hunks: -49,7 +49,7 @@ def model_kwargs(tp_size: int = 4, *, attention_dp: bool = Fal...; symbols: model_kwargs, touching `model_kwargs`; `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` modified +86/-12 (98 lines); hunks: -605,7 +605,10 @@ impl_cls = impl_class_for(report) # raises, with the full t...; -839,14 +842,85 @@ Add a member to `MoEDep` or `MoEEnvFlag` and a probe funct....
- Code diff details:
  - `tests/integration/defs/test_deepseek_v41_ced.py` modified +2/-1 (3 lines); hunks: -15,6 +15,7; -56,7 +57,7 @@ def ced_llm():; symbols: ced_llm
  - `tests/integration/defs/deepseek_v41_serving.py` modified +1/-1 (2 lines); hunks: -49,7 +49,7 @@ def model_kwargs(tp_size: int = 4, *, attention_dp: bool = Fal...; symbols: model_kwargs
  - `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` modified +86/-12 (98 lines); hunks: -605,7 +605,10 @@ impl_cls = impl_class_for(report) # raises, with the full t...; -839,14 +842,85 @@ Add a member to `MoEDep` or `MoEEnvFlag` and a probe funct...
- Key code excerpts:

```diff
diff -- tests/integration/defs/test_deepseek_v41_ced.py
@@ -15,6 +15,7 @@
+from test_common.moe_tactics import sm100f_moe_tactic_or_cutlass
@@ -56,7 +57,7 @@ def ced_llm():
-        moe_config={"backend": "TRTLLM"},
+        moe_config={"tactic": sm100f_moe_tactic_or_cutlass("trtllm_gen")},
diff -- tests/integration/defs/deepseek_v41_serving.py
@@ -49,7 +49,7 @@ def model_kwargs(tp_size: int = 4, *, attention_dp: bool = False) -> dict[str, o
-        "moe_config": {"backend": "CUTLASS", "disable_finalize_fusion": True},
+        "moe_config": {"tactic": "cutlass", "disable_finalize_fusion": True},
diff -- tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md
@@ -605,7 +605,10 @@ impl_cls = impl_class_for(report)      # raises, with the full trail, if nothing
-to any `backend` other than `AUTO`. Validation is split in two. Parsing a
+to any `backend` other than `AUTO`. A selection is either a pin (a tactic) or
+auto (neither set); `backend` literals other than `AUTO` are planned for
+deprecation (see [Pin or auto](#pin-or-auto-what-a-selection-promises)).
+Validation is split in two. Parsing a
@@ -839,14 +842,85 @@ Add a member to `MoEDep` or `MoEEnvFlag` and a probe function to the table in
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/test_deepseek_v41_ced.py` modified +2/-1; `tests/integration/defs/deepseek_v41_serving.py` modified +1/-1
  - runtime: `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md` modified +86/-12
- Risk and verification: The selected diff files include tests in `tests/integration/defs/test_deepseek_v41_ced.py`, `tests/integration/defs/deepseek_v41_serving.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22364 - [TRTLLM-16622][perf] DeepSeek-V4.1: Engram decode hashes and history scatter in one launch, pair gathers and a prologue fork

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22364
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`; associated commits `6e0b82f87d69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +861/-110, 1478 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +244/-29 (273 lines); hunks: -26,7 +26,7; -70,7 +70,7; symbols: __init__, _EngramKvPair, launch_on, take, touching `__init__, _EngramKvPair, launch_on`; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +4/-0 (4 lines); hunks: -87,11 +87,15 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _hash_provider, touching `_hash_provider`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +244/-29 (273 lines); hunks: -26,7 +26,7; -70,7 +70,7; symbols: __init__, _EngramKvPair, launch_on, take
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +4/-0 (4 lines); hunks: -87,11 +87,15 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:; symbols: _hash_provider
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -26,7 +26,7 @@
-from tensorrt_llm._utils import mpi_disabled
+from tensorrt_llm._utils import is_blackwell_datacenter, mpi_disabled
@@ -70,7 +70,7 @@
-from ..utils import AuxStreamType, MxFp8QuantizedTensor
+from ..utils import AuxStreamType, MxFp8QuantizedTensor, decode_stream_priority
@@ -94,6 +94,7 @@
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -87,11 +87,15 @@ def _hash_provider(num_heads: int) -> EngramHashProvider:
+    provider._moduli_keys = {0: tuple(tuple(moduli) for moduli in provider._moduli_ints[0])}
+    provider._cached_hash_stacks = {}
+    provider._multiplier_stack = None
+    provider._moduli_stack = (provider._moduli_keys[0],)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +244/-29
  - tests: `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22355 - [TRTLLM-16622][perf] DeepSeek-V4.1: cheaper executor, scheduler and sampler host work per step

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22355
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; associated commits `886ac90c524c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 40 files, +890/-223, 2144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-5 (11 lines); hunks: -3890,11 +3890,12 @@ def prepare_request_inputs(; symbols: prepare_request_inputs, touching `prepare_request_inputs`; `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2180,6 +2180,7 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; symbols: test_adp_replay_counts_follow_final_execution, touching `test_adp_replay_counts_follow_final_execution`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-5 (11 lines); hunks: -3890,11 +3890,12 @@ def prepare_request_inputs(; symbols: prepare_request_inputs
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2180,6 +2180,7 @@ def test_adp_replay_counts_follow_final_execution(monkeypa...; symbols: test_adp_replay_counts_follow_final_execution
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -3890,11 +3890,12 @@ def prepare_request_inputs(
-        contexts.extend(
-            request
-            for request in scheduled_requests.generation_requests
-            if not request.is_dummy and request.py_request_id in promoted_context_request_ids
-        )
+        if promoted_context_request_ids:
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -2180,6 +2180,7 @@ def test_adp_replay_counts_follow_final_execution(monkeypatch, mode, speculative
+            cuda_graph_runner=None,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-5
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22363 - [TRTLLM-16622][perf] DeepSeek-V4.1: MoE decode at attention TP with FC1-only TRTLLM-Gen runs, a CuTe DSL FC2, one-cluster routing and dynamic EP

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22363
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; associated commits `97e061417cce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +1944/-220, 3100 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +16/-1 (17 lines); hunks: -18,7 +18,7; -70,6 +70,7; symbols: _AttentionDPEngramEmbeddings, DeepseekV41Model, __init__, touching `_AttentionDPEngramEmbeddings, DeepseekV41Model, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +16/-1 (17 lines); hunks: -18,7 +18,7; -70,6 +70,7; symbols: _AttentionDPEngramEmbeddings, DeepseekV41Model, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -18,7 +18,7 @@
-from dataclasses import dataclass, field
+from dataclasses import dataclass, field, replace
@@ -70,6 +70,7 @@
+from ..moe.fused_moe.impl_contract import MOE_DECODE_OPTIONS, MoEDecodeOptions
@@ -334,6 +335,9 @@ class _AttentionDPEngramEmbeddings:
+# MoE calls of up to this many rows (decode sizes, where the 8-row FC2 cubin tiles run in rounds) take the CuTe DSL
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +16/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22352 - [TRTLLM-16622][feat] DeepSeek-V4.1: restore earlier encoder checkpoints without shortening prefix reuse (KVCacheManagerV2 OPTIONAL endpoints)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22352
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`; associated commits `8727fd0b19e2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +1537/-338, 3294 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +172/-16 (188 lines); hunks: -60,9 +60,10 @@ def _prepare_chunk(manager, request, offset, length):; -77,10 +78,11 @@ def reference(model, metadata, ids, prefix=256, chunks=None,...; symbols: _prepare_chunk, reference, touching `_prepare_chunk, reference`; `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +52/-30 (82 lines); hunks: -109,21 +109,22 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; -132,11 +133,16 @@ def test_partial_global_hit_copies_tail_and_replays_encode...; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery, test_partial_global_hit_copies_tail_and_replays_encoder, test_dummy_context_uses_base_lifecycle_without_publishing, touching `test_snapshot_policy_follows_reuse_and_encoder_recovery, test_partial_global_hit_copies_tail_and_replays_encoder, test_dummy_context_uses_base_lifecycle_without_publishing`; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +13/-6 (19 lines); hunks: -520,7 +520,9 @@ def check(indices, rows, counts, label):; -854,7 +856,7 @@ def cache(local_mapping: Mapping) -> Iterator[tuple]:; symbols: check, _replay_attention, cache, check_floor, touching `check, _replay_attention, cache`; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +265/-134 (399 lines); hunks: -61,7 +61,7 @@ int64_t sumSlotBytes(StorageManager const& storage, CacheLevel...; -130,7 +130,9 @@ KvCache::KvCache(KvCacheManager& manager, ReuseScope reuseSc....
- Code diff details:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +172/-16 (188 lines); hunks: -60,9 +60,10 @@ def _prepare_chunk(manager, request, offset, length):; -77,10 +78,11 @@ def reference(model, metadata, ids, prefix=256, chunks=None,...; symbols: _prepare_chunk, reference
  - `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +52/-30 (82 lines); hunks: -109,21 +109,22 @@ def test_snapshot_policy_follows_reuse_and_encoder_recovery(; -132,11 +133,16 @@ def test_partial_global_hit_copies_tail_and_replays_encode...; symbols: test_snapshot_policy_follows_reuse_and_encoder_recovery, test_partial_global_hit_copies_tail_and_replays_encoder, test_dummy_context_uses_base_lifecycle_without_publishing
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +13/-6 (19 lines); hunks: -520,7 +520,9 @@ def check(indices, rows, counts, label):; -854,7 +856,7 @@ def cache(local_mapping: Mapping) -> Iterator[tuple]:; symbols: check, _replay_attention, cache, check_floor
  - `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +265/-134 (399 lines); hunks: -61,7 +61,7 @@ int64_t sumSlotBytes(StorageManager const& storage, CacheLevel...; -130,7 +130,9 @@ KvCache::KvCache(KvCacheManager& manager, ReuseScope reuseSc...
  - `tensorrt_llm/_torch/attention/backends/sparse/csa2/cache_manager.py` modified +117/-19 (136 lines); hunks: -175,6 +175,18 @@ def _get_replay_capture_window(; -271,7 +283,7 @@ class _CSA2LayerKind(Enum):; symbols: _get_replay_capture_window, _validate_encoder_replay_window, _swa_cache_window, _CSA2LayerKind
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py` modified +172/-16; `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py` modified +52/-30; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +13/-6
  - runtime: `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.cpp` modified +265/-134; `tensorrt_llm/_torch/attention/backends/sparse/csa2/cache_manager.py` modified +117/-19; `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/blockRadixTree.cpp` modified +88/-8; `cpp/tensorrt_llm/nanobind/batch_manager/kvCacheManagerV2.cpp` modified +37/-17; `tensorrt_llm/runtime/kv_cache_manager_v2/__init__.pyi` modified +35/-10
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_deepseek_v41_encoder_replay.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_snapshots.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22370 - [TRTLLM-16622][perf] DeepSeek-V4.1: steady decode-step prepare, row-bounded CSA2 page tables and cross-rank tactic merge

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22370
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; associated commits `7a8a07721021`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 40 files, +3359/-505, 5680 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-3 (25 lines); hunks: -57,7 +57,13; -73,6 +79,7; symbols: DeepseekV41ForCausalLM, runtime_hooks, __pp_init__, forward, touching `DeepseekV41ForCausalLM, runtime_hooks, __pp_init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-3 (25 lines); hunks: -57,7 +57,13; -73,6 +79,7; symbols: DeepseekV41ForCausalLM, runtime_hooks, __pp_init__, forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +22/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22694 - [None][perf] Enable qualified SM107 DeepSeek-V4.1 decode paths

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22694
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; associated commits `837548d6ce55`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +2043/-437, 3542 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +74/-21 (95 lines); hunks: -26,7 +26,7; -360,24 +360,45 @@ def __init__(self, shard: torch.Tensor) -> None:; symbols: __init__, _EngramKvPair, on_first_use, touching `__init__, _EngramKvPair, on_first_use`; `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +93/-0 (93 lines); hunks: -56,6 +56,7; -68,6 +69,98; symbols: test_engram_projection_schedule_follows_topology, init_base, test_engram_consumer_pair_schedule_at_row_limit, test_engram_wkv_pair_joins_projection_once, touching `test_engram_projection_schedule_follows_topology, init_base, test_engram_consumer_pair_schedule_at_row_limit`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +74/-21 (95 lines); hunks: -26,7 +26,7; -360,24 +360,45 @@ def __init__(self, shard: torch.Tensor) -> None:; symbols: __init__, _EngramKvPair, on_first_use
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +93/-0 (93 lines); hunks: -56,6 +56,7; -68,6 +69,98; symbols: test_engram_projection_schedule_follows_topology, init_base, test_engram_consumer_pair_schedule_at_row_limit, test_engram_wkv_pair_joins_projection_once
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -26,7 +26,7 @@
-from tensorrt_llm._utils import is_blackwell_datacenter, mpi_disabled
+from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, mpi_disabled
@@ -360,24 +360,45 @@ def __init__(self, shard: torch.Tensor) -> None:
+# SM107 pairs the small TP8 WKV projections and gathers on the consuming stream.
+_SM107_ENGRAM_PAIR_MAX_ROWS = 8
-    """Two Engram layers' WKV shards ``[rows, out / tp]``, gathered in one launch on the Engram
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -56,6 +56,7 @@
+    _EngramKvPair,
@@ -68,6 +69,98 @@
+@pytest.mark.parametrize(
+    "capability,tp_size,attention_dp,pair_on_consumer,schedule",
+    [
+        ((10, 7), 8, False, True, {0: (1, 14)}),
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +74/-21
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +93/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22367 - [TRTLLM-16622][perf] DeepSeek-V4.1: mHC all-reduce boundaries

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22367
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; associated commits `125850cb2e0b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +833/-128, 1426 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +57/-6 (63 lines); hunks: -206,6 +206,35 @@ def forward(; -245,6 +274,8 @@ def _forward_live_rows(self, hidden_states, positions, attn_...; symbols: forward, _forward, _forward_live_rows, forward_live_rows, touching `forward, _forward, _forward_live_rows`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +57/-6 (63 lines); hunks: -206,6 +206,35 @@ def forward(; -245,6 +274,8 @@ def _forward_live_rows(self, hidden_states, positions, attn_...; symbols: forward, _forward, _forward_live_rows, forward_live_rows
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -206,6 +206,35 @@ def forward(
+        # O-B's TP reduction takes the caller's parameters, e.g. an early PDL trigger.
+        self.o_b_all_reduce_params = all_reduce_params
+        try:
+            return self._forward(
+                position_ids,
+                hidden_states,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +57/-6
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21333 - [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21333
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`; associated commits `b976c4136ca0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +2785/-211, 3881 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +0/-8 (8 lines); hunks: -72,10 +72,6 @@ def __init__(self, model_config: ModelConfig) -> None:; -96,10 +92,6 @@ def draft_config(self):; symbols: __init__, language_model, samples_from_vocab_shards, draft_config, touching `__init__, language_model, samples_from_vocab_shards`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +0/-8 (8 lines); hunks: -72,10 +72,6 @@ def __init__(self, model_config: ModelConfig) -> None:; -96,10 +92,6 @@ def draft_config(self):; symbols: __init__, language_model, samples_from_vocab_shards, draft_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py
@@ -72,10 +72,6 @@ def __init__(self, model_config: ModelConfig) -> None:
-    @property
-    def language_model(self):
-        return self.llm
@@ -96,10 +92,6 @@ def draft_config(self):
-    @property
-    def text_embedding_layer(self):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +0/-8
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22656 - [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22656
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; associated commits `6610b4154cb6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 105 files, +8035/-2093, 12363 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +25/-10 (35 lines); hunks: -20,7 +20,9; -56,9 +58,9 @@ def test_dspark_generation_never_silently_substitutes_missing_...; symbols: test_dspark_generation_never_silently_substitutes_missing_captures, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_stage_collapses_with_previous_not_current_mix, fake_init, touching `test_dspark_generation_never_silently_substitutes_missing_captures, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_stage_collapses_with_previous_not_current_mix`; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +3/-2 (5 lines); hunks: -1258,7 +1258,7 @@ def _run_decoder_pass_graph() -> None:; -1370,7 +1370,7 @@ def test_attention_dp_decoder_pass_graph(parallel_moe_exec...; symbols: _run_decoder_pass_graph, test_attention_dp_decoder_pass_graph, _dep2_engram_config, _run_encoder_pass_graph, touching `_run_decoder_pass_graph, test_attention_dp_decoder_pass_graph, _dep2_engram_config`; `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-1 (3 lines); hunks: -458,6 +458,7 @@ def test_dspark_scratch_preserves_reserved_pages(cache_confi...; -521,7 +522,7 @@ def test_dspark_verification_retains_all_generation_rows(; symbols: test_dspark_scratch_preserves_reserved_pages, test_dspark_verification_retains_all_generation_rows, touching `test_dspark_scratch_preserves_reserved_pages, test_dspark_verification_retains_all_generation_rows`; `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0 (8 lines); hunks: -966,6 +966,14 @@ class LlmRequest(tensorrt_llm.bindings.internal.batch_manag...; symbols: LlmRequest, kv_cache_retention_config, __init__, touching `LlmRequest, kv_cache_retention_config, __init__`.
- Code diff details:
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +25/-10 (35 lines); hunks: -20,7 +20,9; -56,9 +58,9 @@ def test_dspark_generation_never_silently_substitutes_missing_...; symbols: test_dspark_generation_never_silently_substitutes_missing_captures, test_v41_draft_tactic_resolves_against_the_draft_stages_only, test_v41_stage_collapses_with_previous_not_current_mix, fake_init
  - `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +3/-2 (5 lines); hunks: -1258,7 +1258,7 @@ def _run_decoder_pass_graph() -> None:; -1370,7 +1370,7 @@ def test_attention_dp_decoder_pass_graph(parallel_moe_exec...; symbols: _run_decoder_pass_graph, test_attention_dp_decoder_pass_graph, _dep2_engram_config, _run_encoder_pass_graph
  - `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-1 (3 lines); hunks: -458,6 +458,7 @@ def test_dspark_scratch_preserves_reserved_pages(cache_confi...; -521,7 +522,7 @@ def test_dspark_verification_retains_all_generation_rows(; symbols: test_dspark_scratch_preserves_reserved_pages, test_dspark_verification_retains_all_generation_rows
  - `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0 (8 lines); hunks: -966,6 +966,14 @@ class LlmRequest(tensorrt_llm.bindings.internal.batch_manag...; symbols: LlmRequest, kv_cache_retention_config, __init__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -20,7 +20,9 @@
+from test_common.interface_checks import mock_target
+from transformers import PretrainedConfig
@@ -56,9 +58,9 @@ def test_dspark_generation_never_silently_substitutes_missing_captures():
-            worker,
+            (worker),
-            metadata,
diff -- tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py
@@ -1258,7 +1258,7 @@ def _run_decoder_pass_graph() -> None:
-    from test_modeling_deepseekv41 import _tiny_v41_model_config
+    from _torch.modeling.test_modeling_deepseekv41 import _tiny_v41_model_config
@@ -1370,7 +1370,7 @@ def test_attention_dp_decoder_pass_graph(parallel_moe_executor: MPIPoolExecutor
-    from test_modeling_deepseekv41 import RELEASE_CHECKPOINT, V41_TINY_TEXT_CONFIG
+    from _torch.modeling.test_modeling_deepseekv41 import RELEASE_CHECKPOINT, V41_TINY_TEXT_CONFIG
@@ -1502,6 +1502,7 @@ def _run_encoder_pass_graph() -> None:
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_ced.py
@@ -458,6 +458,7 @@ def test_dspark_scratch_preserves_reserved_pages(cache_config, monkeypatch):
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +25/-10; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +3/-2; `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py` modified +2/-1
  - runtime: `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_ced.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21052 - [TRTLLM-13419][perf] Batch multimodal encoder inputs across requests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21052
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/deepseek_v41_vision.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py`, `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`; associated commits `921ec5a63bba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 39 files, +2498/-917, 5240 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +70/-18 (88 lines); hunks: -26,6 +26,7; -198,6 +199,9 @@ def test_complete_vision_and_aligner_match_reference(; symbols: test_complete_vision_and_aligner_match_reference, test_wrapper_encodes_image_spans_and_tracks_active_positions, test_wrapper_bounds_image_batches, encode, touching `test_complete_vision_and_aligner_match_reference, test_wrapper_encodes_image_spans_and_tracks_active_positions, test_wrapper_bounds_image_batches`; `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +61/-26 (87 lines); hunks: -11,16 +11,22; -185,42 +191,71 @@ def load_image_weight(; symbols: load_image_weight, _encode_images, encode_multimodal_inputs, get_language_model_extra_forward_kwargs, touching `load_image_weight, _encode_images, encode_multimodal_inputs`; `tensorrt_llm/_torch/models/deepseek_v41_vision.py` modified +27/-16 (43 lines); hunks: -63,7 +63,7 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:; -75,19 +75,19 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:; symbols: __init__, forward, _DeepseekV41VisionAttention, touching `__init__, forward, _DeepseekV41VisionAttention`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +70/-18 (88 lines); hunks: -26,6 +26,7; -198,6 +199,9 @@ def test_complete_vision_and_aligner_match_reference(; symbols: test_complete_vision_and_aligner_match_reference, test_wrapper_encodes_image_spans_and_tracks_active_positions, test_wrapper_bounds_image_batches, encode
  - `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +61/-26 (87 lines); hunks: -11,16 +11,22; -185,42 +191,71 @@ def load_image_weight(; symbols: load_image_weight, _encode_images, encode_multimodal_inputs, get_language_model_extra_forward_kwargs
  - `tensorrt_llm/_torch/models/deepseek_v41_vision.py` modified +27/-16 (43 lines); hunks: -63,7 +63,7 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:; -75,19 +75,19 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:; symbols: __init__, forward, _DeepseekV41VisionAttention
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py
@@ -26,6 +26,7 @@
+from tensorrt_llm._torch.pyexecutor.engine.multimodal import setup_mm_encoder_attn_metadata
@@ -198,6 +199,9 @@ def test_complete_vision_and_aligner_match_reference(
+    torch.testing.assert_close(model(patches.flatten(2), 4, 5), model(patches, 4, 5))
+    patch = patches[:1].flatten(1)
+    torch.testing.assert_close(model(patch.unsqueeze(0), 1, 1), model(patch, 1, 1).unsqueeze(0))
@@ -217,27 +221,41 @@ def test_wrapper_encodes_image_spans_and_tracks_active_positions(
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py
@@ -11,16 +11,22 @@
+    MultimodalItemMetadata,
+    MultimodalItemPartition,
-from tensorrt_llm.inputs.multimodal import MultimodalParams
+from tensorrt_llm.inputs.multimodal import MULTIMODAL_ENCODER_ITEM_METADATA_KEY, MultimodalParams
-from .modeling_multimodal_mixin import MultimodalModelMixin
+from .modeling_multimodal_mixin import (
diff -- tensorrt_llm/_torch/models/deepseek_v41_vision.py
@@ -63,7 +63,7 @@ def __init__(self, config: DeepseekV41VisionConfig) -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py` modified +70/-18
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41_multimodal.py` modified +61/-26; `tensorrt_llm/_torch/models/deepseek_v41_vision.py` modified +27/-16
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_deepseek_v41_multimodal.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22368 - [TRTLLM-16622][perf] DeepSeek-V4.1: CSA2 small-M decode with keys-as-M direct decode, rotated-back output and projection prefetch

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22368
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; associated commits `8ff2f5ffb6fc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +1318/-157, 2516 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +3/-0 (3 lines); hunks: -1895,6 +1895,9 @@ def forward(self, attn_metadata, *args, **kwargs):; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +3/-0 (3 lines); hunks: -1895,6 +1895,9 @@ def forward(self, attn_metadata, *args, **kwargs):; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1895,6 +1895,9 @@ def forward(self, attn_metadata, *args, **kwargs):
+            join_swa_refresh = getattr(attn_metadata, "join_swa_refresh_fork", None)
+            if join_swa_refresh is not None:
+                join_swa_refresh()
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22866 - [None][feat] BREAKING: Support V4.1 CTX DSpark with unified draft KV

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22866
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/deepseek_v41.py`, `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tensorrt_llm/_torch/speculative/dspark_v41.py` and 8 files; associated commits `39a2b2959adf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +4514/-315, 6808 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +170/-7 (177 lines); hunks: -14,9 +14,9; -27,12 +27,17; symbols: __init__, _draft_sparse_config, _DSv41DSparkContextBlock, _DSv41DSparkContextDraftModel, touching `__init__, _draft_sparse_config, _DSv41DSparkContextBlock`; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +45/-6 (51 lines); hunks: -1240,6 +1240,21 @@ def _mhc_split(; -1297,6 +1312,7 @@ def forward(; symbols: _mhc_split, _capture_pass_rows, capture, _mhc_fused_allreduce, touching `_mhc_split, _capture_pass_rows, capture`; `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +11/-0 (11 lines); hunks: -592,6 +592,17 @@ def disagg_context_decoder_skipping_enabled(bounded_replay_...; symbols: disagg_context_decoder_skipping_enabled, disagg_context_draft_kv_only_enabled, layout_for_role, touching `disagg_context_decoder_skipping_enabled, disagg_context_draft_kv_only_enabled, layout_for_role`; `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +7/-0 (7 lines); hunks: -45,6 +45,7; -68,11 +69,13 @@ class PassRows:; symbols: PassRows, clear, live_counts, _replay, touching `PassRows, clear, live_counts`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +170/-7 (177 lines); hunks: -14,9 +14,9; -27,12 +27,17; symbols: __init__, _draft_sparse_config, _DSv41DSparkContextBlock, _DSv41DSparkContextDraftModel
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +45/-6 (51 lines); hunks: -1240,6 +1240,21 @@ def _mhc_split(; -1297,6 +1312,7 @@ def forward(; symbols: _mhc_split, _capture_pass_rows, capture, _mhc_fused_allreduce
  - `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +11/-0 (11 lines); hunks: -592,6 +592,17 @@ def disagg_context_decoder_skipping_enabled(bounded_replay_...; symbols: disagg_context_decoder_skipping_enabled, disagg_context_draft_kv_only_enabled, layout_for_role
  - `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +7/-0 (7 lines); hunks: -45,6 +45,7; -68,11 +69,13 @@ class PassRows:; symbols: PassRows, clear, live_counts, _replay
  - `tensorrt_llm/_torch/speculative/dspark_v41.py` added +776/-0 (776 lines); hunks: -0,0 +1,776; symbols: DSparkCopySite, DSv41DSparkWorker, __init__, _allocate_context_storage
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -14,9 +14,9 @@
-The worker owns separate per-stage sliding-window context KV. It seeds those
-windows from target layer-entry captures and back-fills all accepted positions;
-the draft block attends non-causally to its own positions. V4.1 differs from V4
+The CSA2 manager owns the per-stage draft KV pages. The worker seeds those
+pages from target layer-entry captures and back-fills accepted positions.
+The draft block attends non-causally to its own positions. V4.1 differs from V4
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
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +170/-7; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +45/-6; `tensorrt_llm/_torch/configs/deepseek_v41.py` modified +11/-0; `tensorrt_llm/_torch/models/deepseekv41_decoder_graph.py` modified +7/-0; `tensorrt_llm/_torch/speculative/dspark_v41.py` added +776/-0
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41_pages.py` added +449/-0; `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +175/-2; `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py` modified +70/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41_pages.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`, `tests/unittest/_torch/multi_gpu/test_deepseek_v41_attention_dp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22880 - [https://nvbugs/7144939][fix] DeepSeek-V4.1: compile row-count-specialized kernels during warmup

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22880
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; associated commits `593014ea7d32`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +362/-43, 663 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0 (11 lines); hunks: -1782,6 +1782,17 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: __init__, prewarm_decode_kernels, _precompute_engram_kv, touching `__init__, prewarm_decode_kernels, _precompute_engram_kv`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0 (11 lines); hunks: -1782,6 +1782,17 @@ def __init__(self, model_config: ModelConfig[PretrainedCo...; symbols: __init__, prewarm_decode_kernels, _precompute_engram_kv
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +11/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23345 - [https://nvbugs/7191154][docs] Clarify support for DS v4.1 Flash

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23345
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; associated commits `60960846d78d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +23/-34, 97 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +21/-32 (53 lines); hunks: -3630,28 +3630,6 @@ def assert_load_complete(self) -> None:; -3672,8 +3650,8 @@ def _candidate_source_ratio(text: PretrainedConfig, candid...; symbols: assert_load_complete, _candidate_prefilter_is_wired, _candidate_inert_up_to_positions, _candidate_source_ratio, touching `assert_load_complete, _candidate_prefilter_is_wired, _candidate_inert_up_to_positions`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +21/-32 (53 lines); hunks: -3630,28 +3630,6 @@ def assert_load_complete(self) -> None:; -3672,8 +3650,8 @@ def _candidate_source_ratio(text: PretrainedConfig, candid...; symbols: assert_load_complete, _candidate_prefilter_is_wired, _candidate_inert_up_to_positions, _candidate_source_ratio
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +21/-32
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23330 - [https://nvbugs/7191627][fix] Restrict CuteDSL NVFP4 FC1 output zeroing to dense all-to-all layouts

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23330
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`; associated commits `2846327dc01f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +434/-7, 655 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-0 (36 lines); hunks: -14,8 +14,11; -44,6 +47,7; symbols: _nvfp4_input, _preserve_env_var, _run_shared_moe, touching `_nvfp4_input, _preserve_env_var, _run_shared_moe`; `tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py` modified +46/-3 (49 lines); hunks: -14,6 +14,7; -66,6 +67,11; symbols: run_moe, run_moe_nvfp4, touching `run_moe, run_moe_nvfp4`; `tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py` modified +6/-2 (8 lines); hunks: -155,6 +155,10 @@ def supports_post_quant_dispatch(self) -> bool:; -211,7 +215,7 @@ def dispatch(; symbols: supports_post_quant_dispatch, dispatch_output_is_compact, is_workload_feasible, dispatch, touching `supports_post_quant_dispatch, dispatch_output_is_compact, is_workload_feasible`; `tensorrt_llm/_torch/moe/fused_moe/communication/base.py` modified +4/-0 (4 lines); hunks: -172,6 +172,10 @@ def carries_unrouted_rows(self) -> bool:; symbols: carries_unrouted_rows, dispatch_output_is_compact, uses_internal_dispatch_quantization, touching `carries_unrouted_rows, dispatch_output_is_compact, uses_internal_dispatch_quantization`.
- Code diff details:
  - `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-0 (36 lines); hunks: -14,8 +14,11; -44,6 +47,7; symbols: _nvfp4_input, _preserve_env_var, _run_shared_moe
  - `tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py` modified +46/-3 (49 lines); hunks: -14,6 +14,7; -66,6 +67,11; symbols: run_moe, run_moe_nvfp4
  - `tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py` modified +6/-2 (8 lines); hunks: -155,6 +155,10 @@ def supports_post_quant_dispatch(self) -> bool:; -211,7 +215,7 @@ def dispatch(; symbols: supports_post_quant_dispatch, dispatch_output_is_compact, is_workload_feasible, dispatch
  - `tensorrt_llm/_torch/moe/fused_moe/communication/base.py` modified +4/-0 (4 lines); hunks: -172,6 +172,10 @@ def carries_unrouted_rows(self) -> bool:; symbols: carries_unrouted_rows, dispatch_output_is_compact, uses_internal_dispatch_quantization
  - `tensorrt_llm/_torch/moe/fused_moe/impl_contract.py` modified +3/-0 (3 lines); hunks: -736,6 +736,9 @@ class MoECommPlan:; symbols: MoECommPlan
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py
@@ -14,8 +14,11 @@
+import os
+from collections.abc import Iterator
+from contextlib import contextmanager, nullcontext
@@ -44,6 +47,7 @@
+from tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency import DeepEPLowLatency
@@ -154,6 +158,19 @@ def _nvfp4_input(x: torch.Tensor, scale: torch.Tensor) -> Fp4QuantizedTensor:
diff -- tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py
@@ -14,6 +14,7 @@
+import functools
@@ -66,6 +67,11 @@
+# Maximum moe_ep_size / effective_top_k ratio for FC1 whole-buffer zeroing on
+# padded all-to-all outputs; sparser layouts use moe_output_memset_inplace.
+# Measured on GB300 (SM103), DeepSeek-V4, balanced routing: EP 2-32 at top_k 6, EP 4 at top_k 3.
+FC1_ZERO_MAX_EP_PER_TOP_K = 2
diff -- tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py
@@ -155,6 +155,10 @@ def supports_post_quant_dispatch(self) -> bool:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +36/-0
  - runtime: `tensorrt_llm/_torch/moe/fused_moe/cutedsl/grouped_gemm/nvfp4.py` modified +46/-3; `tensorrt_llm/_torch/moe/fused_moe/communication/deep_ep.py` modified +6/-2; `tensorrt_llm/_torch/moe/fused_moe/communication/base.py` modified +4/-0; `tensorrt_llm/_torch/moe/fused_moe/impl_contract.py` modified +3/-0; `tensorrt_llm/_torch/moe/fused_moe/moe_scheduler.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22792 - [TRTLLM-18168][feat] DeepSeek-V4.1: Flash NVFP4 modeling_v2 targets

- Status/date: merged / 2026-12-07T07:53:24Z

The [PR](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) adds three hand-written ModelingV2 targets for the Flash NVFP4 disaggregated deployment on GB300. Full patch inventory: 221 files, +42,381/−2, 43,819 git diff lines. The review below follows the router, refusal conditions, weight format, per-step dispatch and accuracy callers. The many individual op wrappers and their numeric tests were inventoried separately; GPU numerics were not rerun here.

The router accepts the text architecture, or the text part of a vision checkpoint served with its encoder disabled. It requires SM103, the Flash shape (40 layers, hidden size 5,120, 384 routed experts, query LoRA rank 1,280), NVFP4 routed experts on every layer, FP8 KV and CSA2. The refusal list also checks 128-token pages and a candidate-source layer. In auto mode a refused configuration uses the built-in model. Use `modeling_v2="require"` when measuring a target so an unsupported configuration fails visibly. [Router](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py#L74-L159) · [Refusal conditions](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/limits.py#L100-L160) · [Resolver](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/_router_index.py#L382-L419)

| Target | Parallel layout in the router |
|---|---|
| `dep2` | Context deployment, 2 ranks, attention DP, MoE TP1/EP2. Speculative decoding is refused. |
| `dep` | Generation deployment, 8 or 32 ranks, attention DP, MoE TP1 with EP spanning the world. |
| `tep8` | Generation deployment, 8 ranks, attention TP8 with attention DP disabled, MoE TP4/EP2. |

A target is selected when the engine starts. Each step then chooses its own attention path. In `dep` and `tep8`, a generation-only eager step with uneven request lengths can use paged decode. Above 4,096 rows an eager step uses the general path, while generation graph warmup and capture still select paged decode. `dep2` also requires uniform rows. The actual generation predicate in `dep` is:

```python
decode = getattr(attn_metadata, "num_contexts", 1) == 0 and (
    step.n <= _PAGED_MAX_ROWS or graph
)
```

[Layout selection](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py#L167-L226) · [Per-step caller](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py#L1354-L1370) · [Selector test matrix](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_target_select.py)

For accuracy the upstream harness sets `require` and runs each layout as an aggregated engine over GSM8K. On base `2c9473ea8b8`, the authors report real DSpark acceptance length 2.880 vs 2.882 for the 8-rank MegaMoE target and built-in baseline. Their separate device-time and AgentX comparisons fixed draft acceptance, including 1.9 tokens for the c7000 point. Those measurements have different denominators and revision histories. The two-node DEP4 stress case below exercises a separate topology. [Accuracy harness](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/accuracy/modeling_v2/deepseek_v41/_common.py#L15-L40) · [PR measurements and revisions](https://github.com/NVIDIA/TensorRT-LLM/pull/22792)

### PR #22971 - [TRTLLM-18337][test] Add multi-node DeepSeek V4.1 Flash stress coverage

- Status/date: merged / 2026-12-07T07:53:24Z

The [PR](https://github.com/NVIDIA/TensorRT-LLM/pull/22971) adds a QA-only two-node test for native KV transfer and post-stress quality. Full git diff: 13 files, 1,738 lines (+1,323/−141). Reviewed the registered case, both worker configurations, client accounting, peer deadlines and GSM8K/DSpark checks. Each node hosts one four-GPU attention-DP/EP worker. Both roles configure DSpark with five drafts for compatible cache transfer. This layout has four ranks per model and falls outside the three ModelingV2 targets above. [Role configuration](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml) · [QA entry](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/test_lists/qa/functional/llm_function_multinode.yml)

AIPerf attempts 50,000 requests at concurrency 512, with 8,192 input tokens, mean 1,024 output tokens and a 10% cancellation rate. The harness excludes cancellations from the error fraction, then reads the exported records to enforce both coverage floors:

```yaml
  min_cancelled_requests: 2500
  # Require sustained decoding even if client cancellation behavior changes.
  min_successful_requests: 40000
```

An export dominated by cancellations can show a low error rate while doing very little successful decoding. The landed CPU tests reject that case and count metadata-marked cancellations separately. After the load, the live workers must still answer GSM8K. The acceptance gate divides total completion tokens by total reconstructed iterations and requires at least 3.0. In the PR author's earlier build `16e5ae851b`, 44,900 requests completed and 5,100 were cancelled. The authors identify that run as predating DSpark on both roles. A result for the merged configuration requires a fresh two-node run. [Coverage and post-stress caller](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/stress_test/disaggregated/test_multinode.py#L395-L464) · [Acceptance calculation](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/integration/defs/deepseek_v41_gsm8k.py#L183-L222) · [CPU regression tests](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tests/unittest/others/test_multinode_stress_gates.py)

### PR #22291 - [None][feat] Refuse modeling_v2 step targets for engine features they do not declare

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22291
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py`; associated commits `ec2bca8d523b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +1427/-130, 2549 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +24/-14 (38 lines); hunks: -155,6 +155,7; -433,6 +434,7; symbols: _PrefillStep, _prefill_cuda_graph_supported, PrefillTarget, mtp_forward, touching `_PrefillStep, _prefill_cuda_graph_supported, PrefillTarget`; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py` modified +24/-13 (37 lines); hunks: -104,6 +104,7; -256,6 +257,7; symbols: _PrefillStep, _prefill_cuda_graph_supported, PrefillTarget, _on_decode_stream, touching `_PrefillStep, _prefill_cuda_graph_supported, PrefillTarget`; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` modified +14/-4 (18 lines); hunks: -77,6 +77,7; -1674,6 +1675,15 @@ def _context_spans(step: "_Step", attn_metadata) -> list:; symbols: _context_spans, _static_eplb, PrefillTarget, forward, touching `_context_spans, _static_eplb, PrefillTarget`; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +17/-0 (17 lines); hunks: -64,6 +64,7; -150,6 +151,7; symbols: _Step, _breakable_prefill_cuda_graph, PrefillTarget, forward, touching `_Step, _breakable_prefill_cuda_graph, PrefillTarget`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +24/-14 (38 lines); hunks: -155,6 +155,7; -433,6 +434,7; symbols: _PrefillStep, _prefill_cuda_graph_supported, PrefillTarget, mtp_forward
  - `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py` modified +24/-13 (37 lines); hunks: -104,6 +104,7; -256,6 +257,7; symbols: _PrefillStep, _prefill_cuda_graph_supported, PrefillTarget, _on_decode_stream
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` modified +14/-4 (18 lines); hunks: -77,6 +77,7; -1674,6 +1675,15 @@ def _context_spans(step: "_Step", attn_metadata) -> list:; symbols: _context_spans, _static_eplb, PrefillTarget, forward
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +17/-0 (17 lines); hunks: -64,6 +64,7; -150,6 +151,7; symbols: _Step, _breakable_prefill_cuda_graph, PrefillTarget, forward
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py` modified +16/-0 (16 lines); hunks: -12,14 +12,22; -46,6 +54,12 @@ def forward(; symbols: _breakable_prefill_cuda_graph, PrefillTarget, forward, _decode_left_uncompiled
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py
@@ -155,6 +155,7 @@
+from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
@@ -433,6 +434,7 @@
+from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
@@ -3826,6 +3828,18 @@ class _PrefillStep(NamedTuple):
+def _prefill_cuda_graph_supported(feature: PrefillCudaGraph) -> bool:
+    """The breakable prefill graph under attention TP.
diff -- tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py
@@ -104,6 +104,7 @@
+from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
@@ -256,6 +257,7 @@
+from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
@@ -4163,6 +4165,18 @@ class _PrefillStep(NamedTuple):
+def _prefill_cuda_graph_supported(feature: PrefillCudaGraph) -> bool:
+    """The breakable prefill graph under attention TP.
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py
@@ -77,6 +77,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py` modified +24/-14; `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py` modified +24/-13; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py` modified +14/-4; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py` modified +17/-0; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/modeling.py` modified +16/-0; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp2/modeling.py` modified +16/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/modeling.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23187 - [None][perf] mHC: fuse lossless MoeSharedAdd and BF16 MoeCombinePlane into post-collapse norm

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23187
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; associated commits `b85fe6dd3bfc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1864/-73, 2439 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +31/-0 (31 lines); hunks: -69,6 +69,8; -1156,6 +1158,10 @@ def __init__(self, *args, **kwargs):; symbols: __init__, forward, post_load_weights, touching `__init__, forward, post_load_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +31/-0 (31 lines); hunks: -69,6 +69,8; -1156,6 +1158,10 @@ def __init__(self, *args, **kwargs):; symbols: __init__, forward, post_load_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -69,6 +69,8 @@
+    MoeCombinePlane,
+    MoeSharedAdd,
@@ -1156,6 +1158,10 @@ def __init__(self, *args, **kwargs):
+        # Whether the immediate consumer of this layer's deferred MoE output can fold a
+        # lossless MoeCombinePlane / MoeSharedAdd directly into its split boundary.
+        self._v41_next_consumes_folded_moe = False
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +31/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_deepseekv41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23592 - [https://nvbugs/7125228][fix] Prewarm CSA2 query_gemm_rope and FP8 fixup kernels during decoder warmup

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23592
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_query_gemm_rope.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py`; associated commits `3ed35a44490c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +424/-40, 587 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py` modified +66/-0 (66 lines); hunks: -486,3 +486,69 @@ def inputs(seed):; symbols: inputs, test_query_gemm_rope_prewarm_avoids_non_shared_compile, spy_cute_compile, run_decode_prewarm, touching `inputs, test_query_gemm_rope_prewarm_avoids_non_shared_compile, spy_cute_compile`; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py` modified +61/-0 (61 lines); hunks: -462,3 +462,64 @@ def inputs(seed):; symbols: inputs, test_query_gemm_rope_prewarm_avoids_mixed_compile, spy_cute_compile, run_decode_prewarm, touching `inputs, test_query_gemm_rope_prewarm_avoids_mixed_compile, spy_cute_compile`; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +11/-0 (11 lines); hunks: -67,6 +67,7; -703,6 +704,16 @@ def _prep_projections(self, dev):; symbols: _prep_projections, prewarm_decode_kernels, _index_desc, touching `_prep_projections, prewarm_decode_kernels, _index_desc`; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` modified +11/-0 (11 lines); hunks: -50,6 +50,7; -466,6 +467,16 @@ def prep_projections(self, dev):; symbols: prep_projections, prewarm_decode_kernels, _index_desc, touching `prep_projections, prewarm_decode_kernels, _index_desc`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py` modified +66/-0 (66 lines); hunks: -486,3 +486,69 @@ def inputs(seed):; symbols: inputs, test_query_gemm_rope_prewarm_avoids_non_shared_compile, spy_cute_compile, run_decode_prewarm
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py` modified +61/-0 (61 lines); hunks: -462,3 +462,64 @@ def inputs(seed):; symbols: inputs, test_query_gemm_rope_prewarm_avoids_mixed_compile, spy_cute_compile, run_decode_prewarm
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +11/-0 (11 lines); hunks: -67,6 +67,7; -703,6 +704,16 @@ def _prep_projections(self, dev):; symbols: _prep_projections, prewarm_decode_kernels, _index_desc
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` modified +11/-0 (11 lines); hunks: -50,6 +50,7; -466,6 +467,16 @@ def prep_projections(self, dev):; symbols: prep_projections, prewarm_decode_kernels, _index_desc
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_query_gemm_rope.py` modified +9/-0 (9 lines); hunks: -111,6 +111,15 @@ def is_valid(self, x, norm, weight, weight_sw, alpha, pos,...; symbols: is_valid, csa2_query_gemm_rope_prewarm, Csa2QueryGemmFp8
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py
@@ -486,3 +486,69 @@ def inputs(seed):
+def test_query_gemm_rope_prewarm_avoids_non_shared_compile(
+    monkeypatch: pytest.MonkeyPatch,
+) -> None:
+    """DecoderWarmup's decode-kernel prewarm compiles dep2's BF16 query_gemm_rope variant so a
+    1024-row context step whose history naturally exceeds the shared-bank limit hits the cache."""
+    from typing import Any
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py
@@ -462,3 +462,64 @@ def inputs(seed):
+def test_query_gemm_rope_prewarm_avoids_mixed_compile(monkeypatch: pytest.MonkeyPatch) -> None:
+    """DecoderWarmup's decode-kernel prewarm compiles dep's BF16 query_gemm_rope variant so a
+    legal 1025-row mixed step (1024 context + 1 generation, shared=False) hits the cache."""
+    from typing import Any
+    import cutlass.cute as cute
+    from _torch.pyexecutor.engine.runners.decoder.utils import decoder_config, decoder_warmup
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py
@@ -67,6 +67,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py` modified +66/-0; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py` modified +61/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +11/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/attention.py` modified +11/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_query_gemm_rope.py` modified +9/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_attention_layer.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/test_modeling_v2_dep_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23296 - [None][perf] SM103 mHC/Norm: integrate deduplicated 256-bit Q-Norm 80T, TopkReduce, mHC Coef and Cluster PostCollapseNorm

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23296
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; associated commits `192bfdcfc3c5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +5162/-40, 5625 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +20/-0 (20 lines); hunks: -1212,6 +1212,16 @@ def apply(states: torch.Tensor) -> None:; -1410,6 +1420,7 @@ def forward(; symbols: apply, _can_skip_attn_bf16, _mhc_split, forward, touching `apply, _can_skip_attn_bf16, _mhc_split`; `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +61/-0 (61 lines); hunks: -3705,3 +3705,64 @@ def test_hf_draft_loader_without_target_body_keeps_existi...; symbols: test_hf_draft_loader_without_target_body_keeps_existing_weight_path, test_decoder_skip_bf16_gated_to_decode_only_swa_reuse, fake_split, fake_fused, touching `test_hf_draft_loader_without_target_body_keeps_existing_weight_path, test_decoder_skip_bf16_gated_to_decode_only_swa_reuse, fake_split`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +20/-0 (20 lines); hunks: -1212,6 +1212,16 @@ def apply(states: torch.Tensor) -> None:; -1410,6 +1420,7 @@ def forward(; symbols: apply, _can_skip_attn_bf16, _mhc_split, forward
  - `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +61/-0 (61 lines); hunks: -3705,3 +3705,64 @@ def test_hf_draft_loader_without_target_body_keeps_existi...; symbols: test_hf_draft_loader_without_target_body_keeps_existing_weight_path, test_decoder_skip_bf16_gated_to_decode_only_swa_reuse, fake_split, fake_fused
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -1212,6 +1212,16 @@ def apply(states: torch.Tensor) -> None:
+    def _can_skip_attn_bf16(self, attn_metadata, kwargs: dict) -> bool:
+        """Whether SWA/REUSE attention consumes only ``hidden_states_mxfp8`` (safe to omit BF16)."""
+        return (
+            getattr(attn_metadata, "num_ctx_tokens", None) == 0
+            and kwargs.get("row_split") is None
+            and kwargs.get("live_rows") is None
diff -- tests/unittest/_torch/modeling/test_modeling_deepseekv41.py
@@ -3705,3 +3705,64 @@ def test_hf_draft_loader_without_target_body_keeps_existing_weight_path(monkeypa
+@pytest.mark.cpu_only
+@pytest.mark.parametrize(
+    "path,mode_name,num_ctx_tokens,extra_kw,breakable_cg,expected_skip",
+    [
+        ("split", "SWA", 0, {}, False, True),
+        ("deferred", "REUSE", 0, {}, False, True),
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +20/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py` modified +61/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_deepseekv41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23124 - [None][perf] Shorten decode CUDA graph capture at startup

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23124
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py`, `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py`; associated commits `ef6f0449afa5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 86 files, +2174/-195, 3601 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py` modified +22/-0 (22 lines); hunks: -21,6 +21,8; -184,6 +186,26 @@ def test_mega_boundary_cells(cell, certifying): # noqa: F811; symbols: mixes, test_mega_boundary_cells, test_mega_boundary_capture_after_eager_launches_before_any_graph, _post_collapse_args, touching `mixes, test_mega_boundary_cells, test_mega_boundary_capture_after_eager_launches_before_any_graph`; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py` modified +10/-5 (15 lines); hunks: -75,10 +75,11 @@ class HcMegaBoundary(OpWrapper):; -150,8 +151,12 @@ def launch():; symbols: HcMegaBoundary, launch, touching `HcMegaBoundary, launch`; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2039,6 +2039,7 @@ def _compute_engram_hashes(; symbols: _compute_engram_hashes, touching `_compute_engram_hashes`; `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +3/-1 (4 lines); hunks: -35,6 +35,7 @@ hardware:; -64,6 +65,7 @@ server_configs:.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py` modified +22/-0 (22 lines); hunks: -21,6 +21,8; -184,6 +186,26 @@ def test_mega_boundary_cells(cell, certifying): # noqa: F811; symbols: mixes, test_mega_boundary_cells, test_mega_boundary_capture_after_eager_launches_before_any_graph, _post_collapse_args
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py` modified +10/-5 (15 lines); hunks: -75,10 +75,11 @@ class HcMegaBoundary(OpWrapper):; -150,8 +151,12 @@ def launch():; symbols: HcMegaBoundary, launch
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1/-0 (1 lines); hunks: -2039,6 +2039,7 @@ def _compute_engram_hashes(; symbols: _compute_engram_hashes
  - `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +3/-1 (4 lines); hunks: -35,6 +35,7 @@ hardware:; -64,6 +65,7 @@ server_configs:
  - `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` modified +2/-2 (4 lines); hunks: -19,7 +19,7 @@ hardware:; -59,7 +59,7 @@ server_configs:
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py
@@ -21,6 +21,8 @@
+import importlib
@@ -184,6 +186,26 @@ def test_mega_boundary_cells(cell, certifying):  # noqa: F811
+@_SM103
+def test_mega_boundary_capture_after_eager_launches_before_any_graph(monkeypatch):
+    """A capture whose eager launches all ran before any CUDA graph existed takes the kernel: the first eager launch
+    also runs on `torch.cuda.graph`'s default capture stream, creating that stream."""
diff -- tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py
@@ -75,10 +75,11 @@ class HcMegaBoundary(OpWrapper):
-    stream the kernel has not run on eagerly, and an eager launch also runs once on `torch.cuda.graph`'s default
-    capture stream (as stock does), so later captures there can take it. With `mxfp8` the same launch also writes `h`
-    in MXFP8 as `mxfp8_quantize(h, True)` gives it (E4M3 values, swizzled UE8M0 scales; the padding rows of the last
-    128-row scale tile are zeroed, as stock's fused lagged boundary leaves them), the q_a | kv GEMM's input.
+    stream the kernel has not run on eagerly, and the first eager launch also runs once on `torch.cuda.graph`'s
+    default capture stream, creating that stream when no graph has yet (as stock does), so captures there can take
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -2039,6 +2039,7 @@ def _compute_engram_hashes(
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py` modified +22/-0; `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml` modified +3/-1; `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml` modified +2/-2
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py` modified +10/-5; `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/residual/test_modeling_v2_hc_boundary.py`, `tests/scripts/perf-sanity/aggregated/deepseek_v41_flash_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_deepseek_v41_flash_nvfp4_grace_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23591 - [TRTLLM-18601][fix] Fix GB300 post-merge MPI root launch and _precision import in DeepSeek-V4.1 tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23591
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`; associated commits `84c1da9754ba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +34/-8, 81 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +26/-0 (26 lines); hunks: -63,3 +63,29 @@ def test_deadlines_end_before_the_ci_timeouts(launcher, entry):; symbols: test_deadlines_end_before_the_ci_timeouts, test_mpirun_launchers_allow_root_containers, test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers, touching `test_deadlines_end_before_the_ci_timeouts, test_mpirun_launchers_allow_root_containers, test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers`; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py` modified +5/-2 (7 lines); hunks: -428,8 +428,11 @@ def check_trtllm_composition(M) -> None:; symbols: check_trtllm_composition, touching `check_trtllm_composition`; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` modified +1/-0 (1 lines); hunks: -245,6 +245,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks, touching `_spawn_ranks`; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py` modified +1/-0 (1 lines); hunks: -302,6 +302,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks, touching `_spawn_ranks`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +26/-0 (26 lines); hunks: -63,3 +63,29 @@ def test_deadlines_end_before_the_ci_timeouts(launcher, entry):; symbols: test_deadlines_end_before_the_ci_timeouts, test_mpirun_launchers_allow_root_containers, test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py` modified +5/-2 (7 lines); hunks: -428,8 +428,11 @@ def check_trtllm_composition(M) -> None:; symbols: check_trtllm_composition
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` modified +1/-0 (1 lines); hunks: -245,6 +245,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks
  - `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py` modified +1/-0 (1 lines); hunks: -302,6 +302,7 @@ def _spawn_ranks() -> None:; symbols: _spawn_ranks
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py` modified +26/-0; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py` modified +5/-2; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py` modified +1/-0; `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/deepseek_v41/test_modeling_v2_deepseek_v41_launch.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/moe/_moe_a2a_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_placement_invariance.py`, `tests/unittest/_torch/modeling_v2/models/deepseek_v41/_megamoe_target_layer_matrix.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23481 - [TRTLLM-18336][test] Add GLM-5.3-Flash multinode stress coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23481
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`; associated commits `fd0b410c7a6a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +523/-268, 1009 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +10/-5 (15 lines); hunks: -4,22 +4,22; -29,6 +29,7 @@ worker_config:.
- Code diff details:
  - `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +10/-5 (15 lines); hunks: -4,22 +4,22; -29,6 +29,7 @@ worker_config:
- Key code excerpts:

```diff
diff -- tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml
@@ -4,22 +4,22 @@
-# cleanup. The pytest safety limit leaves 30 minutes before the 4-hour job limit.
+# cleanup. CI controls the outer allocation timeout.
-  pytest: 12600
-  accuracy: 7200
+  accuracy: 1200
-# Overrides of deepseek_v41_serving.model_kwargs(attention_dp=True).
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +10/-5
- Risk and verification: The selected diff files include tests in `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22371 - [TRTLLM-16622][perf] DeepSeek-V4.1: DSpark draft with a vocabulary-split head, stage-0 token table, Markov chain and draft MoE

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22371
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_dspark_v41.py`, `tensorrt_llm/_torch/speculative/dspark_v41.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; associated commits `6f690de0e3bc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +4638/-394, 7084 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +32/-1 (33 lines); hunks: -38,8 +38,10; -292,11 +294,40 @@ def remap_dspark_v41_draft_keys(; symbols: remap_dspark_v41_draft_keys, _enable_dspark_draft_moe, DSv41DSparkBlock, __init__, touching `remap_dspark_v41_draft_keys, _enable_dspark_draft_moe, DSv41DSparkBlock`; `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +296/-1 (297 lines); hunks: -35,6 +35,7; -52,6 +53,238 @@ def test_embedded_dspark_metadata_requires_resolved_capture_...; symbols: test_embedded_dspark_metadata_requires_resolved_capture_layers, test_split_head_requires_agreed_group_counts_within_capacity, test_stage0_table_allocation_requires_eligible_capture, test_v41_draft_stage_opts_into_mx_cute_fc2, touching `test_embedded_dspark_metadata_requires_resolved_capture_layers, test_split_head_requires_agreed_group_counts_within_capacity, test_stage0_table_allocation_requires_eligible_capture`; `tensorrt_llm/_torch/speculative/dspark_v41.py` modified +6/-2 (8 lines); hunks: -173,18 +173,20 @@ def _prewarm_draft_pages(self, draft_model, manager) -> None:; -641,6 +643,7 @@ def _draft_gen_block_batched(; symbols: _prewarm_draft_pages, _page_indices, _draft_gen_block_batched, write_backfill, touching `_prewarm_draft_pages, _page_indices, _draft_gen_block_batched`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +32/-1 (33 lines); hunks: -38,8 +38,10; -292,11 +294,40 @@ def remap_dspark_v41_draft_keys(; symbols: remap_dspark_v41_draft_keys, _enable_dspark_draft_moe, DSv41DSparkBlock, __init__
  - `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +296/-1 (297 lines); hunks: -35,6 +35,7; -52,6 +53,238 @@ def test_embedded_dspark_metadata_requires_resolved_capture_...; symbols: test_embedded_dspark_metadata_requires_resolved_capture_layers, test_split_head_requires_agreed_group_counts_within_capacity, test_stage0_table_allocation_requires_eligible_capture, test_v41_draft_stage_opts_into_mx_cute_fc2
  - `tensorrt_llm/_torch/speculative/dspark_v41.py` modified +6/-2 (8 lines); hunks: -173,18 +173,20 @@ def _prewarm_draft_pages(self, draft_model, manager) -> None:; -641,6 +643,7 @@ def _draft_gen_block_batched(; symbols: _prewarm_draft_pages, _page_indices, _draft_gen_block_batched, write_backfill
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_dspark_v41.py
@@ -38,8 +38,10 @@
+from ..moe.fused_moe.trtllm_gen.trtllm_w4a8_mxfp4_mxfp8 import TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl
+    _MOE_CUTE_FC2_ROWS,
@@ -292,11 +294,40 @@ def remap_dspark_v41_draft_keys(
+def _enable_dspark_draft_moe(experts: nn.Module) -> None:
+    backend = getattr(experts, "backend", experts)
+    if isinstance(backend, TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl):
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py
@@ -35,6 +35,7 @@
+from tensorrt_llm._torch.speculative.group_sharded_draft_head import GroupShardedDraftHead
@@ -52,6 +53,238 @@ def test_embedded_dspark_metadata_requires_resolved_capture_layers(layer_ids):
+@pytest.mark.cpu_only
+@pytest.mark.parametrize(
+    "rows, counts, supported",
+    [
diff -- tensorrt_llm/_torch/speculative/dspark_v41.py
@@ -173,18 +173,20 @@ def _prewarm_draft_pages(self, draft_model, manager) -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_dspark_v41.py` modified +32/-1; `tensorrt_llm/_torch/speculative/dspark_v41.py` modified +6/-2
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py` modified +296/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23299 - [None][perf] Blackwell MoE: integrate SM103 Low-M tcgen05 FC1/FC2 kernels and M-way parallel Split-K route-quant

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23299
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_deepseekv41.py`, `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`; associated commits `9622db89d1be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +5460/-82, 6055 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-0 (6 lines); hunks: -382,6 +382,9 @@ class _AttentionDPEngramEmbeddings:; -1695,6 +1698,9 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; symbols: _AttentionDPEngramEmbeddings, __init__, touching `_AttentionDPEngramEmbeddings, __init__`; `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +9/-2 (11 lines); hunks: -402,16 +402,23 @@ def _run_shared_moe(; symbols: _run_shared_moe, run_piece, touching `_run_shared_moe, run_piece`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-0 (6 lines); hunks: -382,6 +382,9 @@ class _AttentionDPEngramEmbeddings:; -1695,6 +1698,9 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; symbols: _AttentionDPEngramEmbeddings, __init__
  - `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +9/-2 (11 lines); hunks: -402,16 +402,23 @@ def _run_shared_moe(; symbols: _run_shared_moe, run_piece
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_deepseekv41.py
@@ -382,6 +382,9 @@ class _AttentionDPEngramEmbeddings:
+# On SM103, native low-M tcgen05 FC1/FC2 kernels serve un-finalized attention-TP MoE calls up to this many rows
+# (MoEDecodeOptions.sm103_lowm_moe_rows).
+_MOE_SM103_LOWM_ROWS = 48
@@ -1695,6 +1698,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs)
+            sm103_lowm_moe_rows=_MOE_SM103_LOWM_ROWS,
+            sm103_lowm_route_quant=True,
diff -- tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py
@@ -402,16 +402,23 @@ def _run_shared_moe(
-                def run_piece(*args):
+                piece_kwargs = []
+                def run_piece(*args, **kwargs):
-                    return full_tp_shared_expert_forward(*args)
+                    piece_kwargs.append(kwargs)
+                    return full_tp_shared_expert_forward(*args, **kwargs)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_deepseekv41.py` modified +6/-0
  - tests: `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py` modified +9/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/moe/test_deepseek_v41_shared_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23500 - [TRTLLM-18168][feat] DeepSeek-V4.1 modeling_v2: multimodal, bounded replay on generation, and default target

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23500
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/a2a_experts.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py`, `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` and 112 files; associated commits `ddf97848ee65`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 121 files, +11928/-417, 14107 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` added +1886/-0 (1886 lines); hunks: -0,0 +1,1886; symbols: _Engram, __init__, load, _lookup, touching `_Engram, __init__, load`; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` added +1668/-0 (1668 lines); hunks: -0,0 +1,1668; symbols: _Engram, __init__, load, _lookup, touching `_Engram, __init__, load`; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` added +1326/-0 (1326 lines); hunks: -0,0 +1,1326; symbols: _note, _sparse_workspace, StepCtx, _unpublished_history, touching `_note, _sparse_workspace, StepCtx`; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` added +1109/-0 (1109 lines); hunks: -0,0 +1,1109; symbols: _note, StepCtx, _unpublished_history, _swa_plan, touching `_note, StepCtx, _unpublished_history`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` added +1886/-0 (1886 lines); hunks: -0,0 +1,1886; symbols: _Engram, __init__, load, _lookup
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` added +1668/-0 (1668 lines); hunks: -0,0 +1,1668; symbols: _Engram, __init__, load, _lookup
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` added +1326/-0 (1326 lines); hunks: -0,0 +1,1326; symbols: _note, _sparse_workspace, StepCtx, _unpublished_history
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` added +1109/-0 (1109 lines); hunks: -0,0 +1,1109; symbols: _note, StepCtx, _unpublished_history, _swa_plan
  - `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` added +404/-0 (404 lines); hunks: -0,0 +1,404; symbols: MegaMoeConfig, local_slots, resolve_megamoe_config, layer_assignments
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/core.py` added +1886/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/core.py` added +1668/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/attention.py` added +1326/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_tp/attention.py` added +1109/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__default/attention_dp/megamoe.py` added +404/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py` modified +270/-31
  - tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_remote_tail.py` added +356/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2/test_modeling_v2_dep2_remote_tail.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23635 - [TRTLLM-18344][test] Add Muse Spark Open two-node stress coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23635
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`; associated commits `24bc9de94656`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +149/-16, 258 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +2/-1 (3 lines); hunks: -79,6 +79,7 @@ stress:.
- Code diff details:
  - `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +2/-1 (3 lines); hunks: -79,6 +79,7 @@ stress:
- Key code excerpts:

```diff
diff -- tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml
@@ -79,6 +79,7 @@ stress:
-  quant_algo: MIXED_PRECISION
+  ref_accuracy: 91.96
+  threshold: 90.05
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml` modified +2/-1
- Risk and verification: The selected diff files include tests in `tests/integration/defs/stress_test/disaggregated/configs/deepseek_v41_flash_1p1d_dep4.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
